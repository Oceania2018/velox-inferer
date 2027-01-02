//! Staging of experts in system RAM for wide steps (`kernels/moe_stage.cu`), one for the shared kernels and every
//! variant's own.

use velox_core::{ExpertBank, Result};

use crate::{status, CudaBuffer};

extern "C" {
    fn velox_moe_stage_reserve(records: *const u8, record_bytes: i64, experts: i32, slots: *mut u8) -> i32;
    fn velox_moe_stage_lend(lend: i32) -> i32;
    fn velox_moe_stage_whole(whole: i32);
    fn velox_moe_stage_map(map: *const f32, slots: *const i32, experts: i32);
}

/// Places the two buffers in the first slots of `bank`'s pool; how many slots that takes, 0 when they cannot lie
/// there. `VELOX_MOE_LEND=0`: never.
pub(crate) fn place(bank: &ExpertBank<'_, CudaBuffer>) -> usize {
    let n = 2 * bank.experts;
    if std::env::var("VELOX_MOE_LEND").is_ok_and(|v| v == "0")
        || bank.slot_bytes != bank.record_bytes
        || bank.slot_count <= n
    {
        return 0;
    }
    // SAFETY: the pool holds slot_count > n slots of record_bytes; the cache keeps experts out of the first n
    // while they are lent.
    if unsafe { reserve(bank, bank.slots.as_ptr().cast_mut().cast()) } == 2 {
        n
    } else {
        0
    }
}

/// Reserves device memory for the buffers unless they have a place already, for kernels that cannot read experts
/// in system RAM themselves. Call while workspaces are sized, so that the budget counts it.
pub fn reserve_moe_stage(bank: &ExpertBank<'_, CudaBuffer>) {
    // SAFETY: no slots named.
    unsafe { reserve(bank, std::ptr::null_mut()) };
}

/// # Safety
/// `slots` is null or the head of a pool that lends its first `2 * bank.experts` slots.
unsafe fn reserve(bank: &ExpertBank<'_, CudaBuffer>, slots: *mut u8) -> i32 {
    let Ok(experts) = i32::try_from(bank.experts) else {
        return 0;
    };
    velox_moe_stage_reserve(bank.records.as_ptr().cast(), bank.record_bytes as i64, experts, slots)
}

/// The cache lends the slots or takes them back.
pub(crate) fn lend(lend: bool) -> Result<()> {
    // SAFETY: no pointers; stream-ordered.
    status(unsafe { velox_moe_stage_lend(i32::from(lend)) }, "expert staging lend")
}

/// The host's copy of `map`, from which the copies ahead are planned.
pub(crate) fn map_written(map: &CudaBuffer, slots: &[i32]) {
    // SAFETY: `slots` is read before the call returns; `map` is only a key.
    unsafe { velox_moe_stage_map(map.as_ptr(), slots.as_ptr(), i32::try_from(slots.len()).unwrap_or(0)) }
}

/// Whether every expert has a slot: nothing is copied then.
pub(crate) fn whole(whole: bool) {
    // SAFETY: no pointers; sets a flag the next wide step reads.
    unsafe { velox_moe_stage_whole(i32::from(whole)) }
}
