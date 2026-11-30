//! KILN Memory Hierarchy Manager.
//!
//! The manager owns the four storage tiers and executes load and evict
//! decisions made by the scheduler. It does not decide what to load.
//!
//! See docs/architecture.md, Layer 2, for the design rationale.

pub mod tier;
pub mod manager;
pub mod policy;
pub mod error;
pub mod expert_cache;
pub mod expert_prefetch;

pub use tier::Tier;
pub use manager::{MemoryManager, TensorId};
pub use policy::{RebalancePolicy, RebalanceReport};
pub use error::{LoadError, EvictError};
pub use expert_cache::{
    default_expert_cache_mb, ExpertCache, ExpertCachePolicy, ExpertCacheStats,
    ExpertCacheTelemetry, ExpertKey, InsertOutcome, PageAlignedBuffer, PageAlignedBufferPool,
    ResizeOutcome, EXPERT_PAGE_SIZE,
};
pub use expert_prefetch::{ExpertPrefetcher, PrefetchCandidate, PrefetchStats};

pub mod predictor_eval;
pub use predictor_eval::{evaluate_predictor_holdout, PredictorHoldoutReport, HoldoutError};

pub mod router_eval;
pub use router_eval::{RouterEvent, GroupedHoldoutReport, RouterEvalError, evaluate_grouped_router_holdout};

pub mod expert_commit_guard;
pub use expert_commit_guard::{ExpertCommitGuard, CommitResult, CommitStats, StageResult};
