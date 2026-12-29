//! KILN runtime. A thin wrapper around llama.cpp's C API.
//! See roadmap v7.0 and docs/runtime-loading-design.md.

pub mod ffi;
pub mod loader;

pub use ffi::{LlamaContext, LlamaError, KvSnapshot};
pub use loader::{find_existing, Library, LoadError};
pub mod profile;
pub use profile::{physical_cores, SystemProfile, Tier};
pub mod runtime_dispatch;
pub mod backends;
pub use runtime_dispatch::{RuntimeBackend, RuntimeDispatcher, RuntimeError, RuntimeOp, RuntimeResult};
pub use backends::llama_cpp::LlamaCppBackend;
pub mod sanity;
pub use sanity::{run_canaries, Canary, SanityError, Watchdog, WatchdogVerdict, CANARIES};

pub mod speculative;
pub use speculative::{draft_ngram, NgramDraftConfig, MAX_DRAFT_TOKENS};

pub use backends::moe_streamed::MoEStreamBackend;
pub use kiln_kernels::{kvq_quantize, kvq_vec_dot, ptq1_gemm_mat, KvqAttentionWorkspace};
