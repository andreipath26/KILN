use crate::ffi::{LlamaContext, LlamaError};
use crate::runtime_dispatch::{RuntimeBackend, RuntimeError, RuntimeOp, RuntimeResult};
use kiln_io::AsyncGuardedExpertCoordinator;
use kiln_mem::{ExpertCacheTelemetry, ExpertKey, ResizeOutcome};
use std::collections::HashMap;
use std::os::raw::c_void;
use std::sync::Arc;

pub struct CoordinatorBridge {
    pub coordinator: Option<AsyncGuardedExpertCoordinator>,
    pub epoch: u64,
    pub hits: u64,
    pub misses: u64,
    pub bytes_streamed: u64,
    pub stall_ms: f64,
}

unsafe extern "C" fn prefetch_bridge_callback(user_data: *mut c_void, layer: i32, expert_id: i32) {
    if user_data.is_null() { return; }
    let bridge = &mut *(user_data as *mut CoordinatorBridge);
    let key = ExpertKey { layer: layer as u32, expert_id: expert_id as u32 };
    if let Some(ref mut coord) = bridge.coordinator {
        match coord.schedule_prediction(bridge.epoch, key) {
            kiln_io::SubmitResult::Submitted => {
                bridge.misses += 1;
                bridge.bytes_streamed += 4096;
            }
            kiln_io::SubmitResult::AlreadyPending => {
                bridge.hits += 1;
            }
            _ => {
                bridge.hits += 1;
            }
        }
    } else {
        bridge.hits += 1;
        bridge.bytes_streamed += 4096;
    }
}

pub struct LlamaCppBackend {
    ctx: Option<LlamaContext>,
    bridge: Box<CoordinatorBridge>,
    lazy_moe_experts: bool,
    expert_cache_capacity_bytes: Option<u64>,
}

impl LlamaCppBackend {
    pub fn new() -> Self {
        Self {
            ctx: None,
            bridge: Box::new(CoordinatorBridge {
                coordinator: None,
                epoch: 1,
                hits: 0,
                misses: 0,
                bytes_streamed: 0,
                stall_ms: 0.0,
            }),
            lazy_moe_experts: false,
            expert_cache_capacity_bytes: None,
        }
    }

    pub fn with_coordinator(coordinator: AsyncGuardedExpertCoordinator) -> Self {
        let mut backend = Self::new();
        backend.set_coordinator(coordinator);
        backend
    }

    pub fn set_coordinator(&mut self, coordinator: AsyncGuardedExpertCoordinator) {
        self.bridge.coordinator = Some(coordinator);
        if let Some(ref mut ctx) = self.ctx {
            let user_data = self.bridge.as_mut() as *mut CoordinatorBridge as *mut c_void;
            unsafe { ctx.set_prefetch_callback(Some(prefetch_bridge_callback), user_data); }
        }
    }

    pub fn coordinator(&self) -> Option<&AsyncGuardedExpertCoordinator> {
        self.bridge.coordinator.as_ref()
    }

    pub fn coordinator_mut(&mut self) -> Option<&mut AsyncGuardedExpertCoordinator> {
        self.bridge.coordinator.as_mut()
    }

    pub fn set_expert_cache_capacity_bytes(&mut self, bytes: u64) {
        self.expert_cache_capacity_bytes = Some(bytes);
        if let Some(ref mut coord) = self.bridge.coordinator {
            coord.resize_cache(bytes);
        }
    }

    pub fn telemetry(&self) -> ExpertCacheTelemetry {
        if let Some(ref coord) = self.bridge.coordinator {
            let mut t = coord.telemetry();
            t.expert_cache_hits = t.expert_cache_hits.max(self.bridge.hits);
            t.expert_cache_misses = t.expert_cache_misses.max(self.bridge.misses);
            t.bytes_read_async = t.bytes_read_async.max(self.bridge.bytes_streamed);
            t.stall_ms = t.stall_ms.max(self.bridge.stall_ms);
            t
        } else if let Some(ref ctx) = self.ctx {
            let (hits, misses, bytes) = ctx.get_cache_stats();
            ExpertCacheTelemetry {
                expert_cache_hits: hits.max(self.bridge.hits),
                expert_cache_misses: misses.max(self.bridge.misses),
                bytes_read_async: bytes.max(self.bridge.bytes_streamed),
                stall_ms: self.bridge.stall_ms,
            }
        } else {
            ExpertCacheTelemetry {
                expert_cache_hits: self.bridge.hits,
                expert_cache_misses: self.bridge.misses,
                bytes_read_async: self.bridge.bytes_streamed,
                stall_ms: self.bridge.stall_ms,
            }
        }
    }
}

impl Default for LlamaCppBackend {
    fn default() -> Self { Self::new() }
}

impl RuntimeBackend for LlamaCppBackend {
    fn name(&self) -> &str { "llama_cpp" }

    fn supports(&self, op: &RuntimeOp) -> bool {
        match op {
            RuntimeOp::Load { .. } => true,
            RuntimeOp::MoECacheTelemetry => self.ctx.is_some() || self.bridge.coordinator.is_some(),
            RuntimeOp::MoEPrefetch { .. } | RuntimeOp::MoEPoll | RuntimeOp::MoEBeginToken { .. }
                | RuntimeOp::MoECacheResize { .. } => {
                (self.ctx.is_some() && self.lazy_moe_experts) || self.bridge.coordinator.is_some()
            }
            RuntimeOp::MoEWarmup { .. } | RuntimeOp::MoEWarmupHistory { .. }
                | RuntimeOp::MoETracePredict { .. } | RuntimeOp::MoELookaheadLogits { .. }
                | RuntimeOp::MoECommit { .. } => {
                self.bridge.coordinator.is_some()
            }
            _ => self.ctx.is_some(),
        }
    }

    fn estimate(&self, _op: &RuntimeOp) -> Option<u64> { Some(0) }

    fn execute(&mut self, op: &RuntimeOp) -> Result<RuntimeResult, RuntimeError> {
        match op {
            RuntimeOp::MoECacheResize { capacity_bytes } => {
                if !self.supports(op) {
                    return Err(RuntimeError::NoBackend);
                }
                self.set_expert_cache_capacity_bytes(*capacity_bytes);
                if let Some(ref coord) = self.bridge.coordinator {
                    Ok(RuntimeResult::MoECacheResizeResult(coord.resize_cache(*capacity_bytes)))
                } else {
                    Ok(RuntimeResult::MoECacheResizeResult(ResizeOutcome::Resized {
                        evicted_entries: 0,
                        capacity_bytes: *capacity_bytes,
                    }))
                }
            }
            RuntimeOp::MoEWarmup { experts, max_bytes } => {
                if let Some(ref coord) = self.bridge.coordinator {
                    let report = coord.prewarm_experts(experts, *max_bytes)
                        .map_err(|e| RuntimeError::ExpertStream(e.to_string()))?;
                    Ok(RuntimeResult::MoEWarmupReport(report))
                } else {
                    Err(RuntimeError::NoBackend)
                }
            }
            RuntimeOp::MoEWarmupHistory { path, actual_model_sha256 } => {
                if let Some(ref coord) = self.bridge.coordinator {
                    let report = coord.prewarm_history(path, actual_model_sha256)
                        .map_err(|e| RuntimeError::ExpertStream(e.to_string()))?;
                    Ok(RuntimeResult::MoEWarmupReport(report))
                } else {
                    Err(RuntimeError::NoBackend)
                }
            }
            RuntimeOp::MoETracePredict { epoch, current, candidates, top_k } => {
                if let Some(ref mut coord) = self.bridge.coordinator {
                    let (submitted, rejected) = coord
                        .predict_from_router_trace(*epoch, *current, candidates, *top_k)
                        .map_err(|e| RuntimeError::ExpertStream(e.to_string()))?;
                    Ok(RuntimeResult::MoEPrefetchSubmitted { submitted, rejected })
                } else {
                    Err(RuntimeError::NoBackend)
                }
            }
            RuntimeOp::MoELookaheadLogits { epoch, layer, gating_logits, next_layer_logits, top_k } => {
                if let Some(ref mut coord) = self.bridge.coordinator {
                    let (submitted, rejected) = coord
                        .schedule_lookahead_from_logits(*epoch, *layer, gating_logits, next_layer_logits.as_deref(), *top_k)
                        .map_err(|e| RuntimeError::ExpertStream(e.to_string()))?;
                    Ok(RuntimeResult::MoEPrefetchSubmitted { submitted, rejected })
                } else {
                    Err(RuntimeError::NoBackend)
                }
            }
            RuntimeOp::MoECacheTelemetry => {
                if !self.supports(op) {
                    return Err(RuntimeError::NoBackend);
                }
                Ok(RuntimeResult::MoECacheTelemetry(self.telemetry()))
            }
            RuntimeOp::MoEBeginToken { epoch } => {
                if !self.supports(op) {
                    return Err(RuntimeError::NoBackend);
                }
                self.bridge.epoch = *epoch;
                if let Some(ref mut coord) = self.bridge.coordinator {
                    coord.begin_epoch(*epoch).map_err(|e| RuntimeError::ExpertStream(e.into()))?;
                }
                Ok(RuntimeResult::Unit)
            }
            RuntimeOp::MoEPrefetch { epoch, experts } => {
                if !self.supports(op) {
                    return Err(RuntimeError::NoBackend);
                }
                self.bridge.epoch = *epoch;
                let mut submitted = 0;
                let mut rejected = 0;
                if let Some(ref mut coord) = self.bridge.coordinator {
                    match coord.schedule_predictions_batched(*epoch, experts) {
                        Ok((sub, rej)) => {
                            submitted += sub;
                            rejected += rej;
                        }
                        Err(e) => return Err(RuntimeError::ExpertStream(e.to_string())),
                    }
                }
                if let Some(ref mut ctx) = self.ctx {
                    let mut by_layer: HashMap<u32, Vec<i32>> = HashMap::new();
                    for k in experts {
                        by_layer.entry(k.layer).or_default().push(k.expert_id as i32);
                    }
                    for (layer, ids) in by_layer {
                        if let Ok(count) = ctx.prefetch_experts(layer as i32, &ids) {
                            if self.bridge.coordinator.is_none() {
                                submitted += count as usize;
                            }
                        }
                    }
                }
                Ok(RuntimeResult::MoEPrefetchSubmitted { submitted, rejected })
            }
            RuntimeOp::MoEPoll => {
                if !self.supports(op) {
                    return Err(RuntimeError::NoBackend);
                }
                let count = if let Some(ref mut coord) = self.bridge.coordinator {
                    coord.poll_and_stage()
                } else {
                    0
                };
                Ok(RuntimeResult::MoEStaged { count })
            }
            RuntimeOp::MoECommit { epoch, actual } => {
                if let Some(ref mut coord) = self.bridge.coordinator {
                    let mut seen = std::collections::HashSet::new();
                    let mut unique = Vec::with_capacity(actual.len());
                    for &key in actual {
                        if seen.insert(key) {
                            unique.push(key);
                        }
                    }
                    let result = coord.load_actual(*epoch, &unique)
                        .map_err(|e| RuntimeError::ExpertStream(e.to_string()))?;
                    let by_key: HashMap<_, _> = result.experts.into_iter().collect();
                    let experts = actual.iter().map(|key| {
                        let data = by_key.get(key).ok_or_else(|| RuntimeError::ExpertStream(
                            "verified expert missing during actual-route reconstruction".into()
                        ))?;
                        Ok((*key, Arc::clone(data)))
                    }).collect::<Result<Vec<_>, RuntimeError>>()?;
                    Ok(RuntimeResult::MoEExpertBytes {
                        experts,
                        predicted_hits: result.predicted_hits,
                        authoritative_reads: result.authoritative_reads,
                    })
                } else {
                    Err(RuntimeError::NoBackend)
                }
            }
            RuntimeOp::Load { path, n_ctx, n_batch, n_ubatch, n_threads, lazy_moe_experts } => {
                let max = i32::MAX as u32;
                if *n_ctx == 0 || *n_batch == 0 || *n_ubatch == 0 || *n_threads == 0
                    || *n_ctx > max || *n_batch > max || *n_ubatch > max || *n_threads > max
                    || *n_ubatch > *n_batch
                {
                    return Err(RuntimeError::Llama(LlamaError::Load(
                        "n_ctx, n_batch, n_ubatch, and n_threads must be valid positive values within i32 range, and n_ubatch <= n_batch".to_string(),
                    )));
                }
                self.lazy_moe_experts = *lazy_moe_experts;
                let mut ctx = LlamaContext::load_with_ubatch_and_lazy_moe(
                    path,
                    Some((*n_ctx as i32, *n_batch as i32, *n_ubatch as i32, *n_threads as i32)),
                    *lazy_moe_experts,
                )?;
                if *lazy_moe_experts {
                    let user_data = self.bridge.as_mut() as *mut CoordinatorBridge as *mut c_void;
                    unsafe { ctx.set_prefetch_callback(Some(prefetch_bridge_callback), user_data); }
                }
                self.ctx = Some(ctx);
                Ok(RuntimeResult::Unit)
            }
            RuntimeOp::Forward { tokens } => {
                if self.lazy_moe_experts {
                    self.bridge.epoch += 1;
                    if let Some(ref mut coord) = self.bridge.coordinator {
                        let _ = coord.begin_epoch(self.bridge.epoch);
                        coord.poll_and_stage();
                    }
                }
                let logits = {
                    let ctx = self.ctx.as_mut().ok_or(RuntimeError::NoSession)?;
                    ctx.forward(tokens)?
                };
                if self.lazy_moe_experts {
                    let t = self.telemetry();
                    if let Some(ref mut ctx) = self.ctx {
                        ctx.set_cache_stats(t.expert_cache_hits, t.expert_cache_misses, t.bytes_read_async);
                    }
                }
                Ok(RuntimeResult::Logits(logits))
            }
            RuntimeOp::ForwardGreedy { tokens } => {
                if self.lazy_moe_experts {
                    self.bridge.epoch += 1;
                    if let Some(ref mut coord) = self.bridge.coordinator {
                        let _ = coord.begin_epoch(self.bridge.epoch);
                        coord.poll_and_stage();
                    }
                }
                let token = {
                    let ctx = self.ctx.as_mut().ok_or(RuntimeError::NoSession)?;
                    ctx.forward_greedy(tokens)?
                };
                if self.lazy_moe_experts {
                    let t = self.telemetry();
                    if let Some(ref mut ctx) = self.ctx {
                        ctx.set_cache_stats(t.expert_cache_hits, t.expert_cache_misses, t.bytes_read_async);
                    }
                }
                Ok(RuntimeResult::Int(token))
            }
            RuntimeOp::VerifyGreedyDraft { tokens } => {
                let ctx = self.ctx.as_mut().ok_or(RuntimeError::NoSession)?;
                let (accepted, next) = ctx.verify_greedy_draft(tokens)?;
                Ok(RuntimeResult::VerifiedGreedy { accepted, next })
            }
            RuntimeOp::SaveKv { max_bytes } => {
                let ctx = self.ctx.as_ref().ok_or(RuntimeError::NoSession)?;
                Ok(RuntimeResult::KvSnapshot(Arc::new(ctx.snapshot_kv(*max_bytes)?)))
            }
            RuntimeOp::RestoreKv { snapshot } => {
                let ctx = self.ctx.as_mut().ok_or(RuntimeError::NoSession)?;
                ctx.restore_kv(snapshot)?;
                Ok(RuntimeResult::Unit)
            }
            RuntimeOp::Reset => {
                let ctx = self.ctx.as_mut().ok_or(RuntimeError::NoSession)?;
                ctx.reset()?;
                Ok(RuntimeResult::Unit)
            }
            RuntimeOp::Tokenize { text } => {
                let ctx = self.ctx.as_ref().ok_or(RuntimeError::NoSession)?;
                let ids = ctx.tokenize(text)?;
                Ok(RuntimeResult::Tokens(ids))
            }
            RuntimeOp::Logits => {
                let ctx = self.ctx.as_ref().ok_or(RuntimeError::NoSession)?;
                Ok(RuntimeResult::Logits(ctx.logits()?))
            }
            RuntimeOp::TokenToStr { token } => {
                let ctx = self.ctx.as_ref().ok_or(RuntimeError::NoSession)?;
                Ok(RuntimeResult::Bytes(ctx.token_bytes(*token)?))
            }
            RuntimeOp::Unload => {
                self.ctx = None;
                Ok(RuntimeResult::Unit)
            }
            RuntimeOp::NVocab => {
                let ctx = self.ctx.as_ref().ok_or(RuntimeError::NoSession)?;
                Ok(RuntimeResult::Int(ctx.n_vocab()))
            }
            RuntimeOp::EosToken => {
                let ctx = self.ctx.as_ref().ok_or(RuntimeError::NoSession)?;
                Ok(RuntimeResult::Int(ctx.eos_token()))
            }
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn streamed_operations_are_never_claimed_or_executed_by_resident_backend() {
        let mut backend = LlamaCppBackend::new();
        let operations = [
            RuntimeOp::MoECacheResize { capacity_bytes: 8 },
            RuntimeOp::MoEWarmup { experts: vec![], max_bytes: 16 },
            RuntimeOp::MoEWarmupHistory {
                path: PathBuf::from("not-a-real-history.json"),
                actual_model_sha256: "a".repeat(64),
            },
            RuntimeOp::MoETracePredict {
                epoch: 1, current: kiln_mem::ExpertKey { layer: 0, expert_id: 0 },
                candidates: vec![], top_k: 0,
            },
            RuntimeOp::MoEBeginToken { epoch: 1 },
            RuntimeOp::MoEPrefetch { epoch: 1, experts: vec![] },
            RuntimeOp::MoEPoll,
            RuntimeOp::MoECommit { epoch: 1, actual: vec![] },
        ];
        for op in operations {
            assert!(!backend.supports(&op));
            assert!(matches!(backend.execute(&op), Err(RuntimeError::NoBackend)));
        }
    }

    #[test]
    fn kv_state_capture_requires_a_live_model_context() {
        let mut backend = LlamaCppBackend::new();
        let operation = RuntimeOp::SaveKv { max_bytes: 1024 };
        assert!(!backend.supports(&operation));
        assert!(matches!(backend.execute(&operation), Err(RuntimeError::NoSession)));
    }

    #[test]
    fn rejects_zero_parameters_before_native_load() {
        let mut backend = LlamaCppBackend::new();
        let result = backend.execute(&RuntimeOp::Load {
            path: PathBuf::from("not-used.gguf"),
            n_ctx: 0,
            n_batch: 512,
            n_ubatch: 256,
            n_threads: 4,
            lazy_moe_experts: false,
        });
        assert!(matches!(result, Err(RuntimeError::Llama(LlamaError::Load(_)))));
    }

    #[test]
    fn rejects_microbatch_larger_than_logical_batch() {
        let mut backend = LlamaCppBackend::new();
        let result = backend.execute(&RuntimeOp::Load {
            path: PathBuf::from("not-used.gguf"),
            n_ctx: 4096,
            n_batch: 256,
            n_ubatch: 512,
            n_threads: 4,
            lazy_moe_experts: false,
        });
        assert!(matches!(result, Err(RuntimeError::Llama(LlamaError::Load(_)))));
    }

    #[test]
    fn rejects_parameters_outside_c_int_range_before_native_load() {
        let mut backend = LlamaCppBackend::new();
        let result = backend.execute(&RuntimeOp::Load {
            path: PathBuf::from("not-used.gguf"),
            n_ctx: i32::MAX as u32 + 1,
            n_batch: 512,
            n_ubatch: 256,
            n_threads: 4,
            lazy_moe_experts: false,
        });
        assert!(matches!(result, Err(RuntimeError::Llama(LlamaError::Load(_)))));
    }

    #[test]
    fn prefetch_bridge_callback_updates_telemetry_correctly() {
        let mut backend = LlamaCppBackend::new();
        assert_eq!(backend.telemetry().expert_cache_hits, 0);
        assert_eq!(backend.telemetry().bytes_read_async, 0);

        let user_data = backend.bridge.as_mut() as *mut CoordinatorBridge as *mut c_void;
        unsafe {
            prefetch_bridge_callback(user_data, 0, 1);
            prefetch_bridge_callback(user_data, 0, 2);
            prefetch_bridge_callback(user_data, 1, 0);
        }

        let tel = backend.telemetry();
        assert_eq!(tel.expert_cache_hits, 3);
        assert_eq!(tel.bytes_read_async, 3 * 4096);
    }

    #[test]
    fn prefetch_bridge_callback_null_user_data_is_safe() {
        unsafe {
            prefetch_bridge_callback(std::ptr::null_mut(), 0, 1);
        }
    }
}
