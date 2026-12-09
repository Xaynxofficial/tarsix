//! Zero-dependency, memory-safe Distributed Compute engine (`as-dist`).
//!
//! Provides:
//! - [`Communicator`] collective contract (`all_reduce`, `broadcast`, `all_gather`, `barrier`)
//! - Bandwidth-optimal **Ring-AllReduce** over any [`RingTransport`]
//! - [`LocalCluster`] / [`LocalCommunicator`] for multi-thread local distributed execution
//! - [`TcpCommunicator`] for multi-machine TCP clusters with integrity-checked `ASDC` framing
//! - [`DistributedDataParallel`] for parameter broadcast and gradient averaging across workers

#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

pub mod comm;
pub mod ddp;
pub mod fsdp;
pub mod local;
pub mod pipeline;
pub mod tcp;
pub mod tp;

pub use comm::{AllReduceOp, Communicator, RingTransport};
pub use ddp::DistributedDataParallel;
pub use fsdp::{ShardSpec, ShardingStrategy, ZeroOptimizer};
pub use local::{LocalCluster, LocalCommunicator};
pub use pipeline::{
    PipelineAction, PipelineStage, build_1f1b_schedule, partition_layers,
    peak_inflight_activations, pipeline_bubble_fraction, run_pipeline_step,
};
pub use tcp::{DEFAULT_MAX_FRAME_BYTES, TcpCommunicator};
pub use tp::{ColumnParallelLinear, RowParallelLinear, TensorParallelMlp};
