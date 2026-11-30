//! Phase 5.3 Linux expert-range reader using io_uring with O_DIRECT, concurrent
//! batch SQE submission, and safe pread + posix_fadvise(POSIX_FADV_WILLNEED) fallback.
//!
//! Portable, buffered reads remain the default fallback. SQPOLL is strictly
//! opt-in: the kernel may deny setup or require features not present on Tier 0.
//! Each ring request uses a dedicated, 4 KiB page-aligned buffer kept alive until
//! its completion CQE is reaped. If submission fails ambiguously, that single
//! allocation is deliberately leaked and the ring is disabled; the reader
//! subsequently uses pread + posix_fadvise.
use std::fs::{File, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::time::Instant;
use io_uring::{opcode, types, IoUring};
use kiln_mem::{PageAlignedBuffer, EXPERT_PAGE_SIZE};
use kiln_models::ExpertTable;

const MAX_READ_CHUNK: usize = 64 * 1024;
const RING_DEPTH: u32 = 32;
const POSIX_FADV_WILLNEED: i32 = 3;

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "loongarch64"
    )
))]
const O_DIRECT_FLAG: i32 = 0o40000;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_DIRECT_FLAG: i32 = 0o200000;

#[cfg(all(
    target_os = "linux",
    not(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "loongarch64",
        target_arch = "aarch64"
    ))
))]
const O_DIRECT_FLAG: i32 = 0o40000;

extern "C" {
    fn posix_fadvise(fd: std::os::fd::RawFd, offset: i64, len: i64, advice: i32) -> i32;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinuxExpertIoMode {
    BufferedFallback,
    IoUring,
    DirectIoUring,
    IoUringSqPoll,
}

pub struct LinuxUringExpertReader {
    source: File,
    direct_source: Option<File>,
    table: ExpertTable,
    ring: Option<IoUring>,
    mode: LinuxExpertIoMode,
    bytes_read_async: u64,
    stall_nanos: u64,
    fadvise_calls: u64,
}

impl LinuxUringExpertReader {
    /// Open and validate a complete expert index before any file reads.
    /// SQPOLL failure automatically falls back to normal io_uring, and ring
    /// setup failure (e.g., ENOSYS / EPERM in restricted containers) falls
    /// back to synchronous pread + posix_fadvise(POSIX_FADV_WILLNEED).
    pub fn open(
        path: &Path,
        table: ExpertTable,
        request_sqpoll: bool,
    ) -> io::Result<Self> {
        let source = File::open(path)?;
        let source_size = source.metadata()?.len();
        table
            .validate(source_size)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;

        let direct_source = OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT_FLAG)
            .open(path)
            .ok();

        let (ring, mode) = if request_sqpoll {
            match IoUring::builder().setup_sqpoll(1000).build(RING_DEPTH) {
                Ok(ring) => (Some(ring), LinuxExpertIoMode::IoUringSqPoll),
                Err(_) => Self::init_standard_ring(direct_source.is_some()),
            }
        } else {
            Self::init_standard_ring(direct_source.is_some())
        };

        Ok(Self {
            source,
            direct_source,
            table,
            ring,
            mode,
            bytes_read_async: 0,
            stall_nanos: 0,
            fadvise_calls: 0,
        })
    }

    /// Open directly in `BufferedFallback` mode (`pread` + `posix_fadvise`),
    /// useful when `io_uring` is disabled by policy or in fallback tests.
    pub fn open_fallback(path: &Path, table: ExpertTable) -> io::Result<Self> {
        let source = File::open(path)?;
        let source_size = source.metadata()?.len();
        table
            .validate(source_size)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
        Ok(Self {
            source,
            direct_source: None,
            table,
            ring: None,
            mode: LinuxExpertIoMode::BufferedFallback,
            bytes_read_async: 0,
            stall_nanos: 0,
            fadvise_calls: 0,
        })
    }

    fn init_standard_ring(has_direct: bool) -> (Option<IoUring>, LinuxExpertIoMode) {
        match IoUring::new(RING_DEPTH) {
            Ok(ring) => {
                let mode = if has_direct {
                    LinuxExpertIoMode::DirectIoUring
                } else {
                    LinuxExpertIoMode::IoUring
                };
                (Some(ring), mode)
            }
            Err(_) => (None, LinuxExpertIoMode::BufferedFallback),
        }
    }

    pub fn mode(&self) -> LinuxExpertIoMode {
        self.mode
    }

    pub fn bytes_read_async(&self) -> u64 {
        self.bytes_read_async
    }

    pub fn stall_ms(&self) -> f64 {
        self.stall_nanos as f64 / 1_000_000.0
    }

    pub fn fadvise_calls(&self) -> u64 {
        self.fadvise_calls
    }

    pub fn has_o_direct(&self) -> bool {
        self.direct_source.is_some()
    }

    fn expert_range(&self, layer: u32, expert_id: u32) -> io::Result<(u64, u64)> {
        let idx = self
            .table
            .ranges
            .binary_search_by_key(&(layer, expert_id), |e| (e.layer, e.expert_id))
            .map_err(|_| {
                io::Error::new(
                    ErrorKind::NotFound,
                    format!("expert ({layer}, {expert_id}) not indexed"),
                )
            })?;
        let info = &self.table.ranges[idx];
        Ok((info.byte_offset, info.byte_length))
    }

    fn advise_willneed(&mut self, offset: u64, len: usize) {
        if len == 0 {
            return;
        }
        unsafe {
            let _ = posix_fadvise(
                self.source.as_raw_fd(),
                offset as i64,
                len as i64,
                POSIX_FADV_WILLNEED,
            );
        }
        self.fadvise_calls = self.fadvise_calls.saturating_add(1);
    }

    fn pread_with_fadvise(&mut self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let started = Instant::now();
        self.advise_willneed(offset, dst.len());
        self.source.read_exact_at(dst, offset)?;
        self.stall_nanos = self
            .stall_nanos
            .saturating_add(started.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        Ok(())
    }

    /// Exactly read one validated expert without copying any unrelated model
    /// bytes. This method returns owned output; callers may then insert it
    /// into the byte-bounded shared expert cache.
    pub fn read_expert(&mut self, layer: u32, expert_id: u32) -> io::Result<Vec<u8>> {
        let (start, len) = self.expert_range(layer, expert_id)?;
        let count = usize::try_from(len).map_err(|_| {
            io::Error::new(ErrorKind::InvalidInput, "expert exceeds address space")
        })?;
        let mut output = vec![0u8; count];
        self.read_exact_at(start, &mut output)?;
        Ok(output)
    }

    pub fn read_expert_into(
        &mut self,
        layer: u32,
        expert_id: u32,
        dst: &mut [u8],
    ) -> io::Result<()> {
        let (start, len) = self.expert_range(layer, expert_id)?;
        if dst.len() as u64 != len {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("buffer size {}, expected {len}", dst.len()),
            ));
        }
        self.read_exact_at(start, dst)
    }

    /// Concurrently submit a batch of expert reads via `io_uring` SQEs (using
    /// `O_DIRECT` when offset/length/buffer are 4 KiB-aligned, or buffered
    /// `IORING_OP_READ` otherwise), with automatic fallback to `posix_fadvise`
    /// + `pread` when `io_uring` is unavailable.
    pub fn read_experts_batch(&mut self, keys: &[(u32, u32)]) -> io::Result<Vec<Vec<u8>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut ranges = Vec::with_capacity(keys.len());
        for &(layer, expert_id) in keys {
            let (offset, len) = self.expert_range(layer, expert_id)?;
            let size = usize::try_from(len).map_err(|_| {
                io::Error::new(ErrorKind::InvalidInput, "expert exceeds address space")
            })?;
            ranges.push((offset, size));
        }

        // If ring is unavailable or any item exceeds MAX_READ_CHUNK, use
        // pre-advised batch or per-expert read_exact_at.
        let can_batch_ring = self.ring.is_some()
            && ranges.iter().all(|&(_, sz)| sz > 0 && sz <= MAX_READ_CHUNK);

        if !can_batch_ring {
            if self.ring.is_none() {
                for &(offset, size) in &ranges {
                    self.advise_willneed(offset, size);
                }
            }
            let mut results = Vec::with_capacity(ranges.len());
            for (offset, size) in ranges {
                let mut buf = vec![0u8; size];
                self.read_exact_at(offset, &mut buf)?;
                results.push(buf);
            }
            return Ok(results);
        }

        let mut results: Vec<Option<Vec<u8>>> = vec![None; ranges.len()];
        let max_batch = RING_DEPTH as usize;
        let mut base = 0usize;
        while base < ranges.len() {
            let end = (base + max_batch).min(ranges.len());
            let slice = &ranges[base..end];
            if self.ring.is_none() {
                for (i, &(offset, size)) in slice.iter().enumerate() {
                    let mut buf = vec![0u8; size];
                    self.pread_with_fadvise(offset, &mut buf)?;
                    results[base + i] = Some(buf);
                }
                base = end;
                continue;
            }

            let mut buffers: Vec<PageAlignedBuffer> = Vec::with_capacity(slice.len());
            for &(_, size) in slice {
                buffers.push(PageAlignedBuffer::new(size)?);
            }

            let started = Instant::now();
            let direct_fd = self.direct_source.as_ref().map(|f| f.as_raw_fd());
            let buffered_fd = self.source.as_raw_fd();

            let mut queued = 0usize;
            {
                let ring = self.ring.as_mut().unwrap();
                for (local_idx, (&(offset, size), buf)) in
                    slice.iter().zip(buffers.iter_mut()).enumerate()
                {
                    let use_direct = direct_fd.is_some()
                        && offset % (EXPERT_PAGE_SIZE as u64) == 0
                        && size % EXPERT_PAGE_SIZE == 0
                        && buf.is_page_aligned();
                    let fd = if use_direct {
                        direct_fd.unwrap()
                    } else {
                        buffered_fd
                    };
                    let entry = opcode::Read::new(
                        types::Fd(fd),
                        buf.as_mut_ptr(),
                        size as u32,
                    )
                    .offset(offset)
                    .build()
                    .user_data(local_idx as u64);

                    if unsafe { ring.submission().push(&entry) }.is_err() {
                        break;
                    }
                    queued += 1;
                }
            }

            if queued != slice.len() {
                // Submission queue couldn't accept all entries; if some were
                // queued, submit & wait for them, or fall back cleanly.
                if queued == 0 {
                    self.mode = LinuxExpertIoMode::BufferedFallback;
                    self.ring = None;
                    for (i, &(offset, size)) in slice.iter().enumerate() {
                        let mut buf = vec![0u8; size];
                        self.pread_with_fadvise(offset, &mut buf)?;
                        results[base + i] = Some(buf);
                    }
                    base = end;
                    continue;
                }
            }

            let submit_res = self.ring.as_mut().unwrap().submit_and_wait(queued);
            self.stall_nanos = self
                .stall_nanos
                .saturating_add(started.elapsed().as_nanos().min(u64::MAX as u128) as u64);

            if submit_res.is_err() {
                // Kernel may still own queued raw pointers; leak buffers and disable ring.
                for buf in buffers.drain(..queued) {
                    std::mem::forget(buf);
                }
                self.mode = LinuxExpertIoMode::BufferedFallback;
                self.ring = None;
                for (i, &(offset, size)) in slice.iter().enumerate() {
                    let mut buf = vec![0u8; size];
                    self.pread_with_fadvise(offset, &mut buf)?;
                    results[base + i] = Some(buf);
                }
                base = end;
                continue;
            }

            let mut reaped = 0usize;
            {
                let ring = self.ring.as_mut().unwrap();
                for cqe in ring.completion() {
                    let idx = cqe.user_data() as usize;
                    let raw = cqe.result();
                    if idx < queued && raw >= 0 {
                        let count = raw as usize;
                        let (offset, size) = slice[idx];
                        if count == size {
                            self.bytes_read_async =
                                self.bytes_read_async.saturating_add(count as u64);
                            results[base + idx] = Some(buffers[idx][..count].to_vec());
                        } else {
                            // Partial read or EOF: complete safely via pread.
                            let mut buf = vec![0u8; size];
                            self.source.read_exact_at(&mut buf, offset)?;
                            results[base + idx] = Some(buf);
                        }
                    } else if idx < queued && raw < 0 {
                        // Kernel reaped the CQE with error (e.g. -EINVAL on O_DIRECT);
                        // disable direct_source if needed and complete via pread.
                        if raw == -22 {
                            self.direct_source = None;
                        }
                        let (offset, size) = slice[idx];
                        let mut buf = vec![0u8; size];
                        self.source.read_exact_at(&mut buf, offset)?;
                        results[base + idx] = Some(buf);
                    }
                    reaped += 1;
                }
            }

            // Any un-reaped items (should not happen after submit_and_wait(queued)):
            if reaped < queued {
                for buf in buffers.drain(..queued) {
                    std::mem::forget(buf);
                }
                self.mode = LinuxExpertIoMode::BufferedFallback;
                self.ring = None;
            }
            for (i, &(offset, size)) in slice.iter().enumerate() {
                if results[base + i].is_none() {
                    let mut buf = vec![0u8; size];
                    self.pread_with_fadvise(offset, &mut buf)?;
                    results[base + i] = Some(buf);
                }
            }
            base = end;
        }

        Ok(results.into_iter().map(|r| r.unwrap()).collect())
    }

    /// Read in bounded segments so native CQE lengths are always <=64 KiB.
    fn read_exact_at(&mut self, mut offset: u64, mut dst: &mut [u8]) -> io::Result<()> {
        while !dst.is_empty() {
            let amount = dst.len().min(MAX_READ_CHUNK);
            let (segment, rest) = dst.split_at_mut(amount);
            if self.ring.is_some() {
                let mut completed = 0usize;
                while completed < segment.len() {
                    let got = self.read_ring_once(
                        offset + completed as u64,
                        &mut segment[completed..],
                    )?;
                    if got == 0 {
                        return Err(io::Error::new(
                            ErrorKind::UnexpectedEof,
                            "empty io_uring expert read",
                        ));
                    }
                    completed += got;
                }
            } else {
                self.pread_with_fadvise(offset, segment)?;
            }
            offset = offset
                .checked_add(amount as u64)
                .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "read offset overflow"))?;
            dst = rest;
        }
        Ok(())
    }

    /// Read a single <=64 KiB request. A 4 KiB page-aligned private buffer is
    /// submitted to the kernel; the caller's destination is never handed to io_uring.
    fn read_ring_once(&mut self, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
        if self.ring.is_none() {
            self.pread_with_fadvise(offset, dst)?;
            return Ok(dst.len());
        }
        let requested = dst.len().min(MAX_READ_CHUNK);
        let mut kernel_buffer = PageAlignedBuffer::new(requested)?;
        let use_direct = self.direct_source.is_some()
            && offset % (EXPERT_PAGE_SIZE as u64) == 0
            && requested % EXPERT_PAGE_SIZE == 0
            && kernel_buffer.is_page_aligned();
        let fd = if use_direct {
            self.direct_source.as_ref().unwrap().as_raw_fd()
        } else {
            self.source.as_raw_fd()
        };
        let entry = opcode::Read::new(
            types::Fd(fd),
            kernel_buffer.as_mut_ptr(),
            requested as u32,
        )
        .offset(offset)
        .build()
        .user_data(1);

        let started = Instant::now();
        // No kernel ownership is transferred if pushing the SQE fails.
        if unsafe { self.ring.as_mut().unwrap().submission().push(&entry) }.is_err() {
            self.mode = LinuxExpertIoMode::BufferedFallback;
            self.ring = None;
            self.pread_with_fadvise(offset, dst)?;
            return Ok(dst.len());
        }

        // Once queued, the kernel may own the raw pointer until completion.
        // If entering the ring fails ambiguously, leak exactly this private
        // buffer, drop/disable the ring, and perform safe buffered fallback.
        if self.ring.as_mut().unwrap().submit_and_wait(1).is_err() {
            std::mem::forget(kernel_buffer);
            self.mode = LinuxExpertIoMode::BufferedFallback;
            self.ring = None;
            self.pread_with_fadvise(offset, dst)?;
            return Ok(dst.len());
        }
        self.stall_nanos = self
            .stall_nanos
            .saturating_add(started.elapsed().as_nanos().min(u64::MAX as u128) as u64);

        let completed = self.ring.as_mut().unwrap().completion().next();
        let Some(cqe) = completed else {
            std::mem::forget(kernel_buffer);
            self.mode = LinuxExpertIoMode::BufferedFallback;
            self.ring = None;
            self.pread_with_fadvise(offset, dst)?;
            return Ok(dst.len());
        };
        let raw = cqe.result();
        if raw < 0 {
            if use_direct && raw == -22 {
                // O_DIRECT rejected (-EINVAL); drop direct_source and retry buffered.
                self.direct_source = None;
                self.pread_with_fadvise(offset, dst)?;
                return Ok(dst.len());
            }
            // A completion reaps the kernel's buffer access; this error can
            // safely use synchronous fallback without retaining the box.
            self.mode = LinuxExpertIoMode::BufferedFallback;
            self.ring = None;
            self.pread_with_fadvise(offset, dst)?;
            return Ok(dst.len());
        }
        let count = usize::try_from(raw)
            .map_err(|_| io::Error::new(ErrorKind::InvalidData, "negative ring completion"))?;
        if count > requested {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "io_uring read exceeded buffer",
            ));
        }
        self.bytes_read_async = self.bytes_read_async.saturating_add(count as u64);
        dst[..count].copy_from_slice(&kernel_buffer[..count]);
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kiln_models::ExpertRange;

    #[test]
    fn exact_expert_reads_and_fallback_are_byte_identical() {
        let root = std::env::temp_dir().join(format!(
            "kiln-uring-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("experts.bin");
        let bytes: Vec<u8> = (0..=255u8).cycle().take(140_000).collect();
        std::fs::write(&path, &bytes).unwrap();
        let table = ExpertTable {
            blob_version: 1,
            blob_size: bytes.len() as u64,
            ranges: vec![
                ExpertRange {
                    layer: 0,
                    expert_id: 0,
                    byte_offset: 0,
                    byte_length: 70_000,
                },
                ExpertRange {
                    layer: 0,
                    expert_id: 1,
                    byte_offset: 70_000,
                    byte_length: 65_000,
                },
            ],
        };
        let mut reader = LinuxUringExpertReader::open(&path, table.clone(), true).unwrap();
        assert_eq!(reader.read_expert(0, 0).unwrap(), bytes[..70_000]);
        let mut buffer = vec![0; 65_000];
        reader.read_expert_into(0, 1, &mut buffer).unwrap();
        assert_eq!(buffer, bytes[70_000..135_000]);
        assert!(reader.read_expert(0, 99).is_err());
        assert!(reader.read_expert_into(0, 1, &mut [0u8; 5]).is_err());

        // Verify fallback mode (pread + posix_fadvise) returns bit-exact bytes.
        let mut fallback = LinuxUringExpertReader::open_fallback(&path, table).unwrap();
        assert_eq!(fallback.mode(), LinuxExpertIoMode::BufferedFallback);
        assert_eq!(fallback.read_expert(0, 0).unwrap(), bytes[..70_000]);
        assert!(fallback.fadvise_calls() > 0);

        drop(reader);
        drop(fallback);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn batch_concurrent_sqe_and_page_aligned_reads_are_bit_exact() {
        let root = std::env::temp_dir().join(format!(
            "kiln-uring-batch-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("experts_4k.bin");
        let bytes: Vec<u8> = (0..=255u8).cycle().take(16 * 4096).collect();
        std::fs::write(&path, &bytes).unwrap();
        let table = ExpertTable {
            blob_version: 1,
            blob_size: bytes.len() as u64,
            ranges: (0..4)
                .map(|id| ExpertRange {
                    layer: 0,
                    expert_id: id,
                    byte_offset: id as u64 * 8192,
                    byte_length: 8192,
                })
                .collect(),
        };
        let mut reader = LinuxUringExpertReader::open(&path, table, false).unwrap();
        let batch = reader
            .read_experts_batch(&[(0, 2), (0, 0), (0, 3), (0, 1)])
            .unwrap();
        assert_eq!(batch.len(), 4);
        assert_eq!(batch[0], bytes[16384..24576]);
        assert_eq!(batch[1], bytes[0..8192]);
        assert_eq!(batch[2], bytes[24576..32768]);
        assert_eq!(batch[3], bytes[8192..16384]);
        if reader.mode() != LinuxExpertIoMode::BufferedFallback {
            assert_eq!(reader.bytes_read_async(), 32768);
        }
        drop(reader);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn invalid_expert_ranges_fail_before_ring_setup() {
        let root = std::env::temp_dir().join(format!(
            "kiln-uring-bad-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("source");
        std::fs::write(&path, [1u8; 16]).unwrap();
        let table = ExpertTable {
            blob_version: 1,
            blob_size: 16,
            ranges: vec![ExpertRange {
                layer: 0,
                expert_id: 0,
                byte_offset: 12,
                byte_length: 8,
            }],
        };
        assert!(LinuxUringExpertReader::open(&path, table, false).is_err());
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();
    }
}
