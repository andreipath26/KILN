//! System profile. Probed at first run, read on every run.
//! See docs/architecture.md.
//!
//! No external crates. Core count from std + Linux sysfs topology. RAM from
//! /proc/meminfo on Linux, sysctl on macOS, GlobalMemoryStatusEx on Windows.
//! The first version targets Linux only; the other platforms return defaults
//! and are flagged in the profile.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct SystemProfile {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_threads: u32,
    pub cpu_cores: u32,
    pub ram_gb: u32,
    /// Stable CPU and total-memory envelope used to invalidate stale saved tuning.
    pub resource_signature: String,
    pub tier: Tier,
    pub probed_at: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tier {
    Tier0,
    Tier1,
    Workstation,
    Server,
}

impl SystemProfile {
    /// Probe the current machine and return a fresh profile.
    pub fn probe() -> Self {
        let cores = logical_cores();
        let physical = detect_physical_cores(cores);
        let ram_gb = read_ram_gb().unwrap_or(8);
        let resource_signature = probe_resource_signature(cores, physical, ram_gb);
        let tier = classify(cores, ram_gb);
        let (n_ctx, n_batch, n_threads) = params_for(tier, physical);
        Self {
            n_ctx,
            n_batch,
            n_threads,
            cpu_cores: cores,
            ram_gb,
            resource_signature,
            tier,
            probed_at: now_iso8601(),
        }
    }

    /// Read the profile from disk, or probe and write if absent.
    pub fn load_or_probe() -> Self {
        let path = profile_path();
        // Never retain CPU/thread/memory assumptions across machine changes
        // (e.g. restored home directory, container or VM resource changes).
        // Preserve user-tuned execution values only while the probed hardware
        // envelope is unchanged and settings remain bounded.
        let fresh = Self::probe();
        if let Ok(text) = fs::read_to_string(&path) {
            if let Some(saved) = parse(&text) {
                if saved.resource_signature == fresh.resource_signature {
                    return saved;
                }
            }
        }
        let _ = fresh.save();
        fresh
    }

    /// Safe default MoE expert cache budget in MiB, scaled to `ram_gb` and
    /// clamped to available RAM headroom on Linux.
    pub fn default_expert_cache_mb(&self) -> u64 {
        let avail_mb = read_available_ram_mb();
        kiln_mem::default_expert_cache_mb(self.ram_gb, avail_mb)
    }

    pub fn save(&self) -> std::io::Result<()> {
        let path = profile_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let text = format!(
            "{{\n  \"n_ctx\": {},\n  \"n_batch\": {},\n  \"n_threads\": {},\n  \"cpu_cores\": {},\n  \"ram_gb\": {},\n  \"resource_signature\": \"{}\",\n  \"tier\": \"{:?}\",\n  \"probed_at\": \"{}\"\n}}\n",
            self.n_ctx, self.n_batch, self.n_threads,
            self.cpu_cores, self.ram_gb, self.resource_signature, self.tier, self.probed_at
        );
        fs::write(&path, text)
    }
}

/// Return the detected physical CPU core count (falling back to logical
/// parallelism when topology metadata is unavailable).
pub fn physical_cores() -> u32 {
    detect_physical_cores(logical_cores())
}

fn logical_cores() -> u32 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4)
}

fn detect_physical_cores(logical: u32) -> u32 {
    sysfs_physical_cores()
        .unwrap_or(logical)
        .clamp(1, logical.max(1))
}

#[cfg(target_os = "linux")]
fn sysfs_physical_cores() -> Option<u32> {
    parse_sysfs_physical_cores(Path::new("/sys/devices/system/cpu"))
}

#[cfg(not(target_os = "linux"))]
fn sysfs_physical_cores() -> Option<u32> {
    None
}

fn parse_sysfs_physical_cores(cpu_root: &Path) -> Option<u32> {
    let entries = fs::read_dir(cpu_root).ok()?;
    let mut cores = HashSet::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue; };
        let Some(suffix) = name.strip_prefix("cpu") else { continue; };
        if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let cpu_dir = entry.path();
        if let Ok(online) = fs::read_to_string(cpu_dir.join("online")) {
            if online.trim() == "0" {
                continue;
            }
        }
        let topology = cpu_dir.join("topology");
        let Ok(core_raw) = fs::read_to_string(topology.join("core_id")) else {
            continue;
        };
        let Ok(core_id) = core_raw.trim().parse::<u32>() else {
            continue;
        };
        let package_id = fs::read_to_string(topology.join("physical_package_id"))
            .ok()
            .and_then(|raw| raw.trim().parse::<u32>().ok())
            .unwrap_or(0);
        cores.insert((package_id, core_id));
    }
    (!cores.is_empty()).then_some(cores.len() as u32)
}

pub fn profile_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        return PathBuf::from(xdg).join("kiln").join("system-profile.json");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".config").join("kiln").join("system-profile.json");
    }
    PathBuf::from("/tmp/kiln-system-profile.json")
}

/// A valid finite cgroup cap is never mistaken for the unlimited
/// sentinel. Use this when classification is performed inside containers.
fn finite_memory_limit(value: &str) -> Option<u64> {
    let text = value.trim();
    if text == "max" || text.is_empty() ||
        !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let bytes = text.parse::<u64>().ok()?;
    (bytes > 0 && bytes < (1u64 << 60)).then_some(bytes)
}

/// Read the tightest memory limit and remaining headroom across the
/// current cgroup and its ancestors. The root cgroup files alone are not
/// sufficient for nested Docker/systemd scopes.
#[cfg(target_os = "linux")]
fn cgroup_memory_budget() -> (Option<u64>, Option<u64>) {
    let groups = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let mut limit_bytes: Option<u64> = None;
    let mut headroom_bytes: Option<u64> = None;

    for line in groups.lines() {
        let mut fields = line.splitn(3, ':');
        let Some(_hierarchy) = fields.next() else { continue; };
        let Some(controllers) = fields.next() else { continue; };
        let Some(membership) = fields.next() else { continue; };
        let (mount, limit_file, usage_file) = if controllers.is_empty() {
            (Path::new("/sys/fs/cgroup"), "memory.max", "memory.current")
        } else if controllers.split(',').any(|controller| controller == "memory") {
            (
                Path::new("/sys/fs/cgroup/memory"),
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
            )
        } else {
            continue;
        };

        for directory in cgroup_ancestor_dirs(mount, membership) {
            let Ok(limit_text) = fs::read_to_string(directory.join(limit_file)) else {
                continue;
            };
            let Some(limit) = finite_memory_limit(&limit_text) else {
                continue;
            };
            limit_bytes = Some(limit_bytes.map_or(limit, |current| current.min(limit)));

            // If a limit is visible but usage cannot be read, assume no
            // headroom. This fails safely instead of treating the whole
            // cgroup limit as free memory.
            let usage = fs::read_to_string(directory.join(usage_file))
                .ok()
                .and_then(|text| text.trim().parse::<u64>().ok());
            let remaining = usage.map_or(0, |used| limit.saturating_sub(used));
            headroom_bytes = Some(
                headroom_bytes.map_or(remaining, |current| current.min(remaining))
            );
        }
    }

    // Keep the historical root-path probe as a fallback for containers that
    // hide /proc/self/cgroup while still exposing the cgroup mount files.
    if limit_bytes.is_none() {
        for (directory, limit_file, usage_file) in [
            (Path::new("/sys/fs/cgroup"), "memory.max", "memory.current"),
            (
                Path::new("/sys/fs/cgroup/memory"),
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
            ),
        ] {
            let Ok(text) = fs::read_to_string(directory.join(limit_file)) else {
                continue;
            };
            let Some(limit) = finite_memory_limit(&text) else {
                continue;
            };
            limit_bytes = Some(limit_bytes.map_or(limit, |current| current.min(limit)));
            let usage = fs::read_to_string(directory.join(usage_file))
                .ok()
                .and_then(|text| text.trim().parse::<u64>().ok());
            let remaining = usage.map_or(0, |used| limit.saturating_sub(used));
            headroom_bytes = Some(headroom_bytes.map_or(remaining, |current| current.min(remaining)));
        }
    }

    (limit_bytes, headroom_bytes)
}

#[cfg(not(target_os = "linux"))]
fn cgroup_memory_budget() -> (Option<u64>, Option<u64>) { (None, None) }

#[cfg(target_os = "linux")]
fn cgroup_ancestor_dirs(mount: &Path, membership: &str) -> Vec<PathBuf> {
    let mut leaf = mount.to_path_buf();
    for component in Path::new(membership).components() {
        match component {
            std::path::Component::RootDir => {}
            std::path::Component::Normal(part) => leaf.push(part),
            _ => return Vec::new(),
        }
    }

    let mut directories = Vec::new();
    let mut current = leaf;
    loop {
        if !current.starts_with(mount) {
            break;
        }
        directories.push(current.clone());
        if current == mount || !current.pop() {
            break;
        }
    }
    directories
}

fn effective_memory_limit() -> Option<u64> {
    cgroup_memory_budget().0
}

fn effective_memory_headroom() -> Option<u64> {
    cgroup_memory_budget().1
}

fn available_memory_bytes(host_available: u64, cgroup_headroom: Option<u64>) -> u64 {
    cgroup_headroom.map_or(host_available, |headroom| host_available.min(headroom))
}

fn effective_ram_gb(meminfo: &str, cap: Option<u64>) -> Option<u32> {
    let line = meminfo.lines().find(|line| line.starts_with("MemTotal:"))?;
    let fields: Vec<_> = line.split_whitespace().collect();
    if fields.len() != 3 || fields[2] != "kB" {
        return None;
    }
    let host_bytes = fields[1].parse::<u64>().ok()?.checked_mul(1024)?;
    let bytes = cap.map_or(host_bytes, |limit| host_bytes.min(limit));
    if bytes == 0 { return None; }
    // Round up: a 512 MiB sandbox has a 1 GiB-class budget, not zero RAM.
    // This value is for safe tier classification, not current MemAvailable.
    let gib = 1024u64 * 1024 * 1024;
    Some((bytes / gib + u64::from(!bytes.is_multiple_of(gib))).min(u32::MAX as u64) as u32)
}

fn read_ram_gb() -> Option<u32> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    effective_ram_gb(&text, effective_memory_limit())
}

/// Current host/cgroup memory headroom in MiB, not total installed RAM.
pub fn read_available_ram_mb() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = fs::read_to_string("/proc/meminfo").ok()?;
        let line = text.lines().find(|line| line.starts_with("MemAvailable:"))?;
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() != 3 || fields[2] != "kB" {
            return None;
        }
        let kib = fields[1].parse::<u64>().ok()?;
        let host_avail_bytes = kib.checked_mul(1024)?;
        let avail_bytes = available_memory_bytes(host_avail_bytes, effective_memory_headroom());
        Some(avail_bytes / (1024 * 1024))
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn probe_resource_signature(logical_cores: u32, physical_cores: u32, ram_gb: u32) -> String {
    let meminfo = fs::read_to_string("/proc/meminfo").ok();
    resource_signature(
        logical_cores,
        physical_cores,
        meminfo.as_deref(),
        effective_memory_limit(),
        ram_gb,
    )
}

fn resource_signature(
    logical_cores: u32,
    physical_cores: u32,
    meminfo: Option<&str>,
    cgroup_limit: Option<u64>,
    ram_gb: u32,
) -> String {
    let host_total_bytes = meminfo.and_then(memtotal_bytes)
        .map(|bytes| bytes.to_string()).unwrap_or_else(|| "unavailable".to_string());
    let cgroup_limit = cgroup_limit
        .map(|bytes| bytes.to_string()).unwrap_or_else(|| "unlimited".to_string());
    format!(
        "logical={logical_cores};physical={physical_cores};host_mem_total={host_total_bytes};cgroup_limit={cgroup_limit};ram_tier={ram_gb}"
    )
}

fn memtotal_bytes(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|line| line.starts_with("MemTotal:"))?;
    let fields: Vec<_> = line.split_whitespace().collect();
    if fields.len() != 3 || fields[2] != "kB" {
        return None;
    }
    fields[1].parse::<u64>().ok()?.checked_mul(1024)
}

fn classify(cores: u32, ram_gb: u32) -> Tier {
    // cores is logical (includes hyperthreads). ram_gb is MemTotal.
    if cores <= 8 && ram_gb <= 16 { Tier::Tier0 }
    else if cores <= 16 && ram_gb <= 32 { Tier::Tier1 }
    else if ram_gb <= 128 { Tier::Workstation }
    else { Tier::Server }
}

fn params_for(tier: Tier, physical_cores: u32) -> (u32, u32, u32) {
    // n_threads pins to physical cores. Hyperthreads do not help a
    // memory-bound matmul; they contend for the same memory bus.
    let threads = physical_cores.max(1);
    match tier {
        Tier::Tier0 => (4096, 512, threads.min(4)),
        Tier::Tier1 => (8192, 1024, threads),
        Tier::Workstation => (32768, 2048, threads),
        Tier::Server => (65536, 4096, threads),
    }
}

fn now_iso8601() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    format!("{}", secs)
}

fn parse(text: &str) -> Option<SystemProfile> {
    // Minimal parser. One value per line, "key": value,.
    let mut p = SystemProfile::probe();
    let mut found = std::collections::HashSet::new();
    for line in text.lines() {
        let line = line.trim().trim_end_matches(',');
        if !line.contains(':') { continue; }
        let mut parts = line.splitn(2, ':');
        let k = parts.next()?.trim().trim_matches('"').trim_matches('{').trim_matches('}');
        let v = parts.next()?.trim().trim_matches('"').trim_matches('{').trim_matches('}');
        match k {
            "n_ctx" => { if !found.insert("n_ctx") { return None; } p.n_ctx = v.parse().ok()?; }
            "n_batch" => { if !found.insert("n_batch") { return None; } p.n_batch = v.parse().ok()?; }
            "n_threads" => { if !found.insert("n_threads") { return None; } p.n_threads = v.parse().ok()?; }
            "cpu_cores" => { if !found.insert("cpu_cores") { return None; } p.cpu_cores = v.parse().ok()?; }
            "ram_gb" => { if !found.insert("ram_gb") { return None; } p.ram_gb = v.parse().ok()?; }
            "resource_signature" => { if !found.insert("resource_signature") { return None; } p.resource_signature = v.to_string(); }
            "probed_at" => { if !found.insert("probed_at") { return None; } p.probed_at = v.to_string(); }
            _ => {}
        }
    }
    let required = ["n_ctx", "n_batch", "n_threads", "cpu_cores", "ram_gb", "resource_signature"];
    if !required.iter().all(|name| found.contains(name)) ||
        p.n_ctx < 128 || p.n_ctx > 131_072 ||
        p.n_batch == 0 || p.n_batch > 4096 || p.n_batch > p.n_ctx ||
        p.n_threads == 0 || p.cpu_cores == 0 || p.n_threads > p.cpu_cores ||
        p.ram_gb == 0 || p.resource_signature.is_empty() || p.probed_at.is_empty() ||
        !p.probed_at.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_returns_sane_values() {
        let p = SystemProfile::probe();
        assert!(p.cpu_cores >= 1);
        assert!(p.n_ctx >= 1024);
        assert!(p.n_threads >= 1);
        assert!(p.n_threads <= p.cpu_cores);
        assert!(p.n_threads <= physical_cores());
    }

    #[test]
    fn sysfs_topology_deduplicates_hyperthreads_and_skips_offline_cpus() {
        let unique = format!(
            "kiln-sysfs-topology-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(unique);
        fs::create_dir(&root).unwrap();

        // Simulate 4C/8T (i7-8650U): 8 logical CPUs across 4 physical core_ids.
        for cpu in 0..8u32 {
            let topo = root.join(format!("cpu{cpu}")).join("topology");
            fs::create_dir_all(&topo).unwrap();
            fs::write(topo.join("physical_package_id"), "0\n").unwrap();
            fs::write(topo.join("core_id"), format!("{}\n", cpu % 4)).unwrap();
        }
        // Unrelated directory should be ignored.
        fs::create_dir_all(root.join("cpufreq")).unwrap();
        assert_eq!(parse_sysfs_physical_cores(&root), Some(4));

        // Simulate 2nd socket with same core_ids -> 6 physical cores total.
        for cpu in 8..10u32 {
            let topo = root.join(format!("cpu{cpu}")).join("topology");
            fs::create_dir_all(&topo).unwrap();
            fs::write(topo.join("physical_package_id"), "1\n").unwrap();
            fs::write(topo.join("core_id"), format!("{}\n", cpu - 8)).unwrap();
        }
        assert_eq!(parse_sysfs_physical_cores(&root), Some(6));

        // Taking both hyperthreads of socket 1 offline reduces physical cores to 4.
        for cpu in 8..10u32 {
            fs::write(root.join(format!("cpu{cpu}")).join("online"), "0\n").unwrap();
        }
        assert_eq!(parse_sysfs_physical_cores(&root), Some(4));

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn cache_headroom_subtracts_current_cgroup_usage() {
        let mib = 1024 * 1024u64;
        assert_eq!(available_memory_bytes(12_000 * mib, Some(2_000 * mib)), 2_000 * mib);
        assert_eq!(available_memory_bytes(12_000 * mib, Some(0)), 0);
        assert_eq!(available_memory_bytes(12_000 * mib, None), 12_000 * mib);
        assert_eq!(
            available_memory_bytes(12_000 * mib, Some(8_000 * mib)),
            8_000 * mib
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_ancestor_dirs_are_scoped_and_reject_parent_traversal() {
        let mount = Path::new("/tmp/kiln-cgroup");
        let dirs = cgroup_ancestor_dirs(mount, "/system.slice/kiln.service");
        assert_eq!(
            dirs,
            vec![
                PathBuf::from("/tmp/kiln-cgroup/system.slice/kiln.service"),
                PathBuf::from("/tmp/kiln-cgroup/system.slice"),
                PathBuf::from("/tmp/kiln-cgroup"),
            ]
        );
        assert!(cgroup_ancestor_dirs(mount, "/../../etc").is_empty());
    }

    #[test]
    fn memory_classification_honors_container_limit() {
        let host = "MemTotal: 33554432 kB\nMemAvailable: 102400 kB\n";
        assert_eq!(effective_ram_gb(host, None), Some(32));
        assert_eq!(effective_ram_gb(host, Some(1024 * 1024 * 1024)), Some(1));
        assert_eq!(effective_ram_gb(host, Some(512 * 1024 * 1024)), Some(1));
        assert_eq!(effective_ram_gb(host, Some(16 * 1024 * 1024 * 1024)), Some(16));
        assert_eq!(effective_ram_gb(host, Some(0)), None);
        assert_eq!(effective_ram_gb("MemTotal: 42 GB\n", None), None);
        assert_eq!(finite_memory_limit("max"), None);
        assert_eq!(finite_memory_limit("9223372036854771712"), None);
        assert_eq!(finite_memory_limit("-1"), None);
        assert_eq!(finite_memory_limit("536870912\n"), Some(536870912));
    }

    #[test]
    fn exact_cgroup_limits_invalidate_same_rounded_ram_tier() {
        let host = "MemTotal: 33554432 kB\nMemAvailable: 102400 kB\n";
        // Two distinct limits fall into the same coarse 1-GiB classification tier.
        assert_eq!(effective_ram_gb(host, Some(512 * 1024 * 1024)), Some(1));
        assert_eq!(effective_ram_gb(host, Some(900 * 1024 * 1024)), Some(1));
        let first = resource_signature(8, 4, Some(host), Some(512 * 1024 * 1024), 1);
        let second = resource_signature(8, 4, Some(host), Some(900 * 1024 * 1024), 1);
        assert_ne!(first, second);
    }

    #[test]
    fn exact_resource_signature_includes_cpu_and_ram_envelope() {
        let host = "MemTotal: 33554432 kB\n";
        assert_eq!(memtotal_bytes(host), Some(32 * 1024 * 1024 * 1024));
        let baseline = resource_signature(8, 4, Some(host), None, 32);
        assert_ne!(baseline, resource_signature(8, 2, Some(host), None, 32));
        assert_ne!(
            baseline,
            resource_signature(8, 4, Some(host), Some(16 * 1024 * 1024 * 1024), 16)
        );
    }

    #[test]
    fn container_scale_hardware_is_not_assigned_host_memory_tier() {
        let ram = effective_ram_gb("MemTotal: 268435456 kB\n", Some(2 * 1024 * 1024 * 1024)).unwrap();
        assert_eq!(ram, 2);
        assert_eq!(classify(4, ram), Tier::Tier0);
    }

    #[test]
    fn tier0_params() {
        let (ctx, batch, threads) = params_for(Tier::Tier0, 4);
        assert_eq!(ctx, 4096);
        assert_eq!(batch, 512);
        assert_eq!(threads, 4);
        let (_, _, vm_threads) = params_for(Tier::Tier0, 2);
        assert_eq!(vm_threads, 2);
    }

    #[test]
    fn corrupted_profile_never_changes_runtime_resource_limits() {
        let profile = SystemProfile::probe();
        let good = format!(
            "{{\n  \"n_ctx\": 4096,\n  \"n_batch\": 512,\n  \"n_threads\": 1,\n  \"cpu_cores\": {},\n  \"ram_gb\": {},\n  \"resource_signature\": \"logical=8;physical=4;host_mem_total=17179869184;cgroup_limit=unlimited;ram_tier=16\",\n  \"probed_at\": \"1234\"\n}}",
            profile.cpu_cores, profile.ram_gb,
        );
        assert!(parse(&good).is_some());
        let legacy = good.replace(
            ",\n  \"resource_signature\": \"logical=8;physical=4;host_mem_total=17179869184;cgroup_limit=unlimited;ram_tier=16\"",
            "",
        );
        assert!(parse(&legacy).is_none(), "pre-signature profiles must be reprobed");
        assert!(parse(&good.replace("\"n_threads\": 1", "\"n_threads\": 0")).is_none());
        assert!(parse(&good.replace("\"n_ctx\": 4096", "\"n_ctx\": 99999999")).is_none());
        assert!(parse(&good.replace("\"n_batch\": 512", "\"n_batch\": 65536")).is_none());
        assert!(parse(&good.replace("\"n_ctx\": 4096", "")).is_none());
        assert!(parse(&good.replacen("\"cpu_cores\":", "\"cpu_cores\": 1,\n  \"cpu_cores\":", 1)).is_none());
    }

    #[test]
    fn roundtrip() {
        let p = SystemProfile::probe();
        let text = format!(
            "{{\n  \"n_ctx\": {},\n  \"n_batch\": {},\n  \"n_threads\": {},\n  \"cpu_cores\": {},\n  \"ram_gb\": {},\n  \"resource_signature\": \"{}\",\n  \"probed_at\": \"{}\"\n}}\n",
            p.n_ctx, p.n_batch, p.n_threads, p.cpu_cores, p.ram_gb, p.resource_signature, p.probed_at
        );
        let q = parse(&text).expect("parse failed");
        assert_eq!(p.n_ctx, q.n_ctx);
        assert_eq!(p.n_batch, q.n_batch);
        assert_eq!(p.n_threads, q.n_threads);
        assert_eq!(p.resource_signature, q.resource_signature);
    }
}
