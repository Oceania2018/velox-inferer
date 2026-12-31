//! Shared shape validation. Every backend calls these before launching work, so a malformed call
//! fails identically on CPU, CUDA and future backends instead of reading out of bounds.

use crate::backend::{
    AttnShape, BlockAttnShape, ConvShape, Copy2dShape, DilatedConvShape, DynConvShape, ExpertBank,
    FullAttnShape, GdnShape, HcCombineShape, HcPreShape, KvStoreShape, MoeRouteShape, NormRopePart,
    NormRopeShape, PleEmbedShape, PrevGateShape, QsaPoolShape, QsaSelectShape, RmsResidualShape,
    RopePosShape, RopeShape, RowGateShape, StoreRowsShape, VitShape, WeightView, KvGatherShape,
};
use crate::error::{Error, Result};
use crate::kv::KvFormat;

/// [`attention_full`] over `seqs` equal-length sequences making up `s.tokens`.
pub fn attention_full_seqs(
    q: usize,
    k: usize,
    v: usize,
    out: usize,
    s: &FullAttnShape,
    seqs: usize,
) -> Result<()> {
    if seqs == 0 || s.tokens % seqs != 0 {
        return Err(Error::Shape(format!(
            "attention_full: {} tokens are not {seqs} equal sequences",
            s.tokens
        )));
    }
    attention_full(q, k, v, out, s)
}

/// [`crate::Backend::probe_pool`]: `[heads, width]` probes, `seqs` equal sequences.
pub fn probe_pool(u: usize, x: usize, out: usize, s: &crate::backend::ProbePoolShape, seqs: usize) -> Result<()> {
    if s.tokens == 0 || s.heads == 0 || s.width == 0 || seqs == 0 || s.tokens % seqs != 0 {
        return Err(Error::Shape(format!(
            "probe_pool: {s:?} is not {seqs} equal non-empty sequences"
        )));
    }
    need("probe_pool u", u, product(&[s.heads, s.width])?)?;
    need("probe_pool x", x, product(&[s.tokens, s.width])?)?;
    need("probe_pool out", out, product(&[seqs, s.heads, s.width])?)
}

/// [`crate::Backend::attention_pool`]: one `[heads, head_dim]` query, `seqs` equal sequences.
pub fn attention_pool(
    q: usize,
    k: usize,
    v: usize,
    out: usize,
    s: &FullAttnShape,
    seqs: usize,
) -> Result<()> {
    if s.tokens == 0 || s.heads == 0 || s.head_dim == 0 || seqs == 0 || s.tokens % seqs != 0 {
        return Err(Error::Shape(format!(
            "attention_pool: {s:?} is not {seqs} equal non-empty sequences"
        )));
    }
    let width = product(&[s.heads, s.head_dim])?;
    let len = product(&[s.tokens, width])?;
    need("attention_pool q", q, width)?;
    need("attention_pool k", k, len)?;
    need("attention_pool v", v, len)?;
    need("attention_pool out", out, product(&[seqs, width])?)
}

/// [`crate::Backend::lookup_u8`]: `len` source bytes (in f32 words), a 256-entry table.
pub fn lookup_u8(src: usize, lut: usize, dst: usize, len: usize) -> Result<()> {
    need("lookup_u8 src", src, len.div_ceil(4))?;
    need("lookup_u8 lut", lut, 256)?;
    need("lookup_u8 dst", dst, len)
}

/// [`crate::Backend::vit_layers`]: the residual stream `x` and the geometry.
pub fn vit_layers(x: usize, s: VitShape) -> Result<()> {
    if s.rope {
        return Err(Error::Shape("vit_layers: a shape with rope runs through vit_layers_rope".into()));
    }
    vit_geometry(x, s)
}

/// [`crate::Backend::vit_layers_rope`]: as [`vit_layers`], and a rotary shape over the same tokens
/// and heads with `positions` for each of its axes.
pub fn vit_layers_rope(x: usize, s: VitShape, r: &crate::backend::RopePosShape, positions: usize) -> Result<()> {
    if !s.rope
        || r.tokens != s.tokens
        || r.heads != s.heads
        || r.head_dim != s.hidden / s.heads.max(1)
        || r.rotary_dim == 0
        || r.rotary_dim % 2 != 0
        || r.rotary_dim > r.head_dim
        || positions != r.tokens * r.axes
    {
        return Err(Error::Shape(format!("vit_layers_rope: {s:?} with {r:?} and {positions} positions")));
    }
    vit_geometry(x, s)
}

fn vit_geometry(x: usize, s: VitShape) -> Result<()> {
    if s.tokens == 0
        || s.seqs == 0
        || s.tokens % s.seqs != 0
        || s.heads == 0
        || s.hidden % s.heads != 0
        || s.intermediate == 0
    {
        return Err(Error::Shape(format!("vit_layers geometry {s:?}")));
    }
    need("vit_layers x", x, product(&[s.tokens, s.hidden])?)
}

pub fn attention_full(q: usize, k: usize, v: usize, out: usize, s: &FullAttnShape) -> Result<()> {
    if s.tokens == 0 || s.heads == 0 || s.head_dim == 0 {
        return Err(Error::Shape(format!(
            "attention_full dims must be non-zero: {s:?}"
        )));
    }
    let len = product(&[s.tokens, s.heads, s.head_dim])?;
    for (what, have) in [("q", q), ("k", k), ("v", v), ("out", out)] {
        need(&format!("attention_full {what}"), have, len)?;
    }
    Ok(())
}

pub fn layer_norm(
    x: usize,
    weight: usize,
    bias: usize,
    y: usize,
    rows: usize,
    dim: usize,
) -> Result<()> {
    rms_norm(x, weight, y, rows, dim)?;
    need("layer_norm bias", bias, dim)
}

pub fn add_bias(x: usize, bias: usize, rows: usize, dim: usize) -> Result<()> {
    if rows == 0 || dim == 0 {
        return Err(Error::Shape(
            "add_bias rows and dim must be non-zero".into(),
        ));
    }
    need("add_bias x", x, product(&[rows, dim])?)?;
    need("add_bias bias", bias, dim)
}

pub fn snake_beta(x: usize, alpha: usize, inv_beta: usize, rows: usize, dim: usize) -> Result<()> {
    if rows == 0 || dim == 0 {
        return Err(Error::Shape(
            "snake_beta rows and dim must be non-zero".into(),
        ));
    }
    need("snake_beta x", x, product(&[rows, dim])?)?;
    need("snake_beta alpha", alpha, dim)?;
    need("snake_beta inv_beta", inv_beta, dim)
}

/// Largest `limit` [`crate::Backend::sample_to`] accepts (one 1024-thread block sorts 4096).
pub const SAMPLE_MAX: usize = 4096;

/// Arguments of `argmax_rows_to`: `[rows, row_len]` values, the first `limit` of each row ranked,
/// one u32 per row into `dst[dst_offset..]`.
pub fn argmax_rows_to(
    x: usize,
    rows: usize,
    row_len: usize,
    limit: usize,
    dst: usize,
    dst_offset: usize,
) -> Result<()> {
    if rows == 0 || rows > 65535 || limit == 0 || limit > row_len || limit > i32::MAX as usize {
        return Err(Error::Shape(format!(
            "argmax_rows_to: {rows} rows, limit {limit} of {row_len}"
        )));
    }
    need("argmax_rows_to x", x, rows * row_len)?;
    need("argmax_rows_to dst", dst, dst_offset + rows)
}

pub fn sample_to(x: usize, limit: usize, k: usize, dst: usize, dst_offset: usize) -> Result<()> {
    if limit == 0 || limit > x || limit > SAMPLE_MAX {
        return Err(Error::Shape(format!(
            "sample_to: limit {limit} outside 1..={} (and the {x} values)",
            SAMPLE_MAX
        )));
    }
    if k == 0 || k > limit || k > TOP_K_MAX {
        return Err(Error::Shape(format!(
            "sample_to: k {k} outside 1..={}",
            limit.min(TOP_K_MAX)
        )));
    }
    if dst_offset >= dst {
        return Err(Error::Shape(format!(
            "sample_to: slot {dst_offset} past the {dst} slots"
        )));
    }
    Ok(())
}

pub fn repetition_penalty_ids(
    x: usize,
    len: usize,
    ids: usize,
    offset: usize,
    count: usize,
) -> Result<()> {
    if len == 0 || len > SAMPLE_MAX {
        return Err(Error::Shape(format!(
            "repetition_penalty_ids: len {len} outside 1..={SAMPLE_MAX}"
        )));
    }
    need("repetition_penalty_ids x", x, len)?;
    need("repetition_penalty_ids ids", ids, offset + count)
}

pub fn rope_positions(x: usize, positions: &[u32], s: &RopePosShape) -> Result<()> {
    let pairs = s.rotary_dim / 2;
    if s.rotary_dim == 0
        || !s.rotary_dim.is_multiple_of(2)
        || s.rotary_dim > s.head_dim
        || s.axes == 0
    {
        return Err(Error::Shape(format!(
            "rope_positions: bad rotary geometry {s:?}"
        )));
    }
    if s.layout == crate::backend::RopeLayout::Blocked && !pairs.is_multiple_of(s.axes) {
        return Err(Error::Shape(format!(
            "rope_positions: {pairs} pairs do not split into {} axes",
            s.axes
        )));
    }
    if positions.len() != s.axes * s.tokens {
        return Err(Error::Shape(format!(
            "rope_positions: {} positions for {} axes x {} tokens",
            positions.len(),
            s.axes,
            s.tokens
        )));
    }
    need(
        "rope_positions x",
        x,
        product(&[s.tokens, s.heads, s.head_dim])?,
    )
}

/// [`crate::backend::Backend::add_bias_rope`] with a rotary table (`[tokens, rotary_dim]`, from
/// `rope_table`): `rope_positions`'s geometry, minus the positions the table replaces.
pub fn add_bias_rope(x: usize, bias: Option<usize>, table: usize, s: &RopePosShape) -> Result<()> {
    if s.rotary_dim == 0 || !s.rotary_dim.is_multiple_of(2) || s.rotary_dim > s.head_dim {
        return Err(Error::Shape(format!(
            "add_bias_rope: bad rotary geometry {s:?}"
        )));
    }
    let width = product(&[s.heads, s.head_dim])?;
    need("add_bias_rope x", x, product(&[s.tokens, width])?)?;
    if let Some(b) = bias {
        need("add_bias_rope bias", b, width)?;
    }
    need(
        "add_bias_rope table",
        table,
        product(&[s.tokens, s.rotary_dim])?,
    )
}

/// A weight view against its buffer (`buf_slots` f32 slots): layout shape rules, row range, and
/// that the buffer holds the parent's full encoded payload.
pub fn weight<B>(w: &WeightView<'_, B>, buf_slots: usize) -> Result<()> {
    w.format.check_shape(w.parent_rows, w.k)?;
    if w.rows == 0 || w.row_begin + w.rows > w.parent_rows {
        return Err(Error::Shape(format!(
            "weight rows {}+{} outside parent of {} rows",
            w.row_begin, w.rows, w.parent_rows
        )));
    }
    let bytes = w.format.payload_bytes(w.parent_rows, w.k);
    need(
        &format!("{} weight", w.format.name()),
        buf_slots,
        bytes.div_ceil(4),
    )
}

pub fn linear<B>(
    x: usize,
    w: &WeightView<'_, B>,
    w_slots: usize,
    y: usize,
    m: usize,
) -> Result<()> {
    if m == 0 {
        return Err(Error::Shape("linear m must be non-zero".into()));
    }
    weight(w, w_slots)?;
    need("linear x", x, product(&[m, w.k])?)?;
    need("linear y", y, product(&[m, w.rows])?)
}

pub fn embed<B>(
    ids: &[u32],
    table: &WeightView<'_, B>,
    table_slots: usize,
    out: usize,
) -> Result<()> {
    weight(table, table_slots)?;
    if let Some(&bad) = ids.iter().find(|&&i| i as usize >= table.rows) {
        return Err(Error::Shape(format!(
            "token id {bad} outside vocabulary of {}",
            table.rows
        )));
    }
    need("embed out", out, product(&[ids.len(), table.k])?)
}

/// `embed_from`: `count` ids at `ids[offset..]` (a buffer of `ids_slots`), the table and the
/// output extent. The ids themselves are on the device: a backend treats one past the table as
/// a row of zeros.
pub fn embed_from<B>(
    ids_slots: usize,
    offset: usize,
    count: usize,
    table: &WeightView<'_, B>,
    table_slots: usize,
    out: usize,
) -> Result<()> {
    weight(table, table_slots)?;
    need(
        "embed_from ids",
        ids_slots,
        offset.checked_add(count).unwrap_or(usize::MAX),
    )?;
    need("embed_from out", out, product(&[count, table.k])?)
}

fn need(what: &str, have: usize, required: usize) -> Result<()> {
    if have < required {
        return Err(Error::Shape(format!(
            "{what}: buffer has {have} elements, needs {required}"
        )));
    }
    Ok(())
}

fn product(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::Shape(format!("dimension product overflows: {dims:?}")))
}

pub fn matmul(x: usize, w: usize, y: usize, m: usize, n: usize, k: usize) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Err(Error::Shape(format!(
            "matmul dims must be non-zero: m={m} n={n} k={k}"
        )));
    }
    need("matmul x", x, product(&[m, k])?)?;
    need("matmul w", w, product(&[n, k])?)?;
    need("matmul y", y, product(&[m, n])?)
}

pub fn rms_norm(x: usize, weight: usize, y: usize, rows: usize, dim: usize) -> Result<()> {
    if rows == 0 || dim == 0 {
        return Err(Error::Shape(
            "rms_norm rows and dim must be non-zero".into(),
        ));
    }
    let total = product(&[rows, dim])?;
    need("rms_norm x", x, total)?;
    need("rms_norm weight", weight, dim)?;
    need("rms_norm y", y, total)
}

pub fn rope(x: usize, s: &RopeShape) -> Result<()> {
    if s.rotary_dim == 0 || !s.rotary_dim.is_multiple_of(2) || s.rotary_dim > s.head_dim {
        return Err(Error::Shape(format!(
            "rope rotary_dim must be even, non-zero and <= head_dim {}, got {}",
            s.head_dim, s.rotary_dim
        )));
    }
    need("rope x", x, product(&[s.tokens, s.heads, s.head_dim])?)
}

pub fn conv1d(x: usize, weight: usize, state: usize, out: usize, s: &ConvShape) -> Result<()> {
    if s.tokens == 0 || s.channels == 0 || s.width < 2 {
        return Err(Error::Shape(format!(
            "conv1d needs tokens, channels > 0 and width >= 2: {s:?}"
        )));
    }
    let rows = product(&[s.row0 + s.tokens, s.channels])?;
    need("conv1d x", x, rows)?;
    need("conv1d weight", weight, product(&[s.width, s.channels])?)?;
    need("conv1d state", state, product(&[s.width - 1, s.channels])?)?;
    need("conv1d out", out, rows)
}

pub fn gdn(
    qkv: usize,
    ab: usize,
    a_log: usize,
    dt_bias: usize,
    state: usize,
    out: usize,
    s: &GdnShape,
) -> Result<()> {
    if s.tokens == 0 || s.k_heads == 0 || s.v_heads == 0 || s.k_dim == 0 || s.v_dim == 0 {
        return Err(Error::Shape(format!(
            "gated_delta_net dims must be non-zero: {s:?}"
        )));
    }
    if !s.v_heads.is_multiple_of(s.k_heads) {
        return Err(Error::Shape(format!(
            "v_heads {} not divisible by k_heads {}",
            s.v_heads, s.k_heads
        )));
    }
    need(
        "gdn qkv",
        qkv,
        product(&[s.row0 + s.tokens, s.qkv_width()])?,
    )?;
    need("gdn ab", ab, product(&[s.row0 + s.tokens, 2 * s.v_heads])?)?;
    need("gdn a_log", a_log, s.v_heads)?;
    need("gdn dt_bias", dt_bias, s.v_heads)?;
    need("gdn state", state, product(&[s.v_heads, s.v_dim, s.k_dim])?)?;
    need(
        "gdn out",
        out,
        product(&[s.row0 + s.tokens, s.v_heads, s.v_dim])?,
    )
}

/// The rows of `windows` windows of `tokens` rows each from `row0`, as one shape's `tokens`.
fn window_rows(windows: usize, tokens: usize, what: &str) -> Result<usize> {
    if windows == 0 {
        return Err(Error::Shape(format!("{what}: no windows")));
    }
    product(&[windows, tokens])
}

/// `Backend::conv1d_silu_windows`: `windows` windows of `s.tokens` rows from `s.row0`.
pub fn conv1d_windows(
    x: usize,
    weight: usize,
    state: usize,
    out: usize,
    s: &ConvShape,
    windows: usize,
) -> Result<()> {
    let tokens = window_rows(windows, s.tokens, "conv1d_silu_windows")?;
    conv1d(x, weight, state, out, &ConvShape { tokens, ..*s })
}

/// `Backend::gated_delta_net_windows`: `windows` windows of `s.tokens` rows from `s.row0`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_windows(
    qkv: usize,
    ab: usize,
    a_log: usize,
    dt_bias: usize,
    state: usize,
    out: usize,
    s: &GdnShape,
    windows: usize,
) -> Result<()> {
    let tokens = window_rows(windows, s.tokens, "gated_delta_net_windows")?;
    gdn(
        qkv,
        ab,
        a_log,
        dt_bias,
        state,
        out,
        &GdnShape { tokens, ..*s },
    )
}

/// `Backend::attention_windows`: f32 keys and values, `s.tokens` query rows in windows of
/// `window` rows over a prefix of `s.pos0` positions.
pub fn attention_windows(
    q: usize,
    k: usize,
    v: usize,
    out: usize,
    s: &AttnShape,
    window: usize,
) -> Result<()> {
    if s.kv != KvFormat::F32 {
        return Err(Error::Shape(format!(
            "attention_windows reads f32 keys and values, not {}",
            s.kv
        )));
    }
    if window == 0 || !s.tokens.is_multiple_of(window) {
        return Err(Error::Shape(format!(
            "attention_windows: {} rows are not whole windows of {window}",
            s.tokens
        )));
    }
    attention(q, k, v, out, s)
}

/// One layer of `Backend::gdn_replay`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_replay_layer(
    qkv: usize,
    conv_out: usize,
    ab: usize,
    a_log: usize,
    dt_bias: usize,
    conv_state: usize,
    ssm: usize,
    cs: &ConvShape,
    gs: &GdnShape,
) -> Result<()> {
    if cs.tokens != gs.tokens || cs.row0 != gs.row0 || cs.channels != gs.qkv_width() {
        return Err(Error::Shape(format!(
            "gdn_replay shapes disagree: {cs:?} {gs:?}"
        )));
    }
    conv1d(qkv, cs.width * cs.channels, conv_state, conv_out, cs)?;
    gdn(
        conv_out,
        ab,
        a_log,
        dt_bias,
        ssm,
        (gs.row0 + gs.tokens) * gs.v_heads * gs.v_dim,
        gs,
    )
}

pub fn elementwise(what: &str, lens: &[usize], len: usize) -> Result<()> {
    for &have in lens {
        need(what, have, len)?;
    }
    Ok(())
}

/// `f32` holds `n` values, `packed` the same values as bf16, two per slot.
pub fn bf16_packed(what: &str, f32: usize, packed: usize, n: usize) -> Result<()> {
    need(what, f32, n)?;
    need(what, packed, n.div_ceil(2))
}

pub fn copy(
    src: usize,
    src_offset: usize,
    dst: usize,
    dst_offset: usize,
    len: usize,
) -> Result<()> {
    let src_end = src_offset
        .checked_add(len)
        .ok_or_else(|| Error::Shape("copy range overflows".into()))?;
    need("copy src", src, src_end)?;
    let end = dst_offset
        .checked_add(len)
        .ok_or_else(|| Error::Shape("copy range overflows".into()))?;
    need("copy dst", dst, end)
}

/// [`copy`] inside one buffer of `len_buf` values; the two ranges must not overlap.
pub fn copy_within(len_buf: usize, src_offset: usize, dst_offset: usize, len: usize) -> Result<()> {
    copy(len_buf, src_offset, len_buf, dst_offset, len)?;
    if src_offset < dst_offset + len && dst_offset < src_offset + len && len > 0 {
        return Err(Error::Shape(format!(
            "copy_within ranges overlap: {src_offset} and {dst_offset}, {len} values"
        )));
    }
    Ok(())
}

pub fn attention(q: usize, k: usize, v: usize, out: usize, s: &AttnShape) -> Result<()> {
    if s.tokens == 0 || s.heads == 0 || s.kv_heads == 0 || s.head_dim == 0 {
        return Err(Error::Shape(format!(
            "attention dims must be non-zero: {s:?}"
        )));
    }
    if !s.heads.is_multiple_of(s.kv_heads) {
        return Err(Error::Shape(format!(
            "heads {} not divisible by kv_heads {}",
            s.heads, s.kv_heads
        )));
    }
    s.kv.check_head_dim(s.head_dim)?;
    let q_len = product(&[s.tokens, s.heads, s.head_dim])?;
    let kv = cache_slots(s.kv, s.kv_len(), s.kv_heads, s.head_dim)?;
    need("attention q", q, q_len)?;
    need("attention k", k, kv)?;
    need("attention v", v, kv)?;
    need("attention out", out, q_len)
}

fn cache_slots(f: KvFormat, positions: usize, kv_heads: usize, head_dim: usize) -> Result<usize> {
    f.cache_slots(positions, kv_heads, head_dim)
        .ok_or_else(|| Error::Shape(format!("KV cache size overflows: {positions} positions")))
}

pub fn kv_store(
    k: usize,
    v: usize,
    k_cache: usize,
    v_cache: usize,
    s: &KvStoreShape,
) -> Result<()> {
    if s.tokens == 0 || s.kv_heads == 0 || s.head_dim == 0 {
        return Err(Error::Shape(format!(
            "kv_store dims must be non-zero: {s:?}"
        )));
    }
    s.format.check_head_dim(s.head_dim)?;
    let rows = product(&[s.tokens, s.kv_heads, s.head_dim])?;
    need("kv_store k", k, rows)?;
    need("kv_store v", v, rows)?;
    let end = s
        .pos0
        .checked_add(s.tokens)
        .ok_or_else(|| Error::Shape("kv_store range overflows".into()))?;
    let cache = cache_slots(s.format, end, s.kv_heads, s.head_dim)?;
    need("kv_store k_cache", k_cache, cache)?;
    need("kv_store v_cache", v_cache, cache)
}

/// `state_pack`: `n` f32 values (whole rows) into a packed state of `fmt`.
pub fn state_pack(src: usize, dst: usize, n: usize, fmt: crate::StateFormat) -> Result<()> {
    fmt.check_len(n)?;
    need("state_pack src", src, n)?;
    need("state_pack dst", dst, fmt.slots(n))
}

/// `state_unpack` reads what `state_pack` writes.
pub fn state_unpack(src: usize, dst: usize, n: usize, fmt: crate::StateFormat) -> Result<()> {
    state_pack(dst, src, n, fmt)
}

/// `kv_load` reads what `kv_store` writes: the same extents.
pub fn kv_load(k_cache: usize, v_cache: usize, k: usize, v: usize, s: &KvStoreShape) -> Result<()> {
    kv_store(k, v, k_cache, v_cache, s)
}

pub fn copy2d(src: usize, dst: usize, s: &Copy2dShape) -> Result<()> {
    if s.rows == 0 || s.cols == 0 {
        return Ok(());
    }
    if s.cols > s.src_stride || s.cols > s.dst_stride {
        return Err(Error::Shape(format!("copy2d: rows overlap: {s:?}")));
    }
    let end = |off: usize, stride: usize| -> Result<usize> {
        product(&[s.rows - 1, stride])?
            .checked_add(off + s.cols)
            .ok_or_else(|| Error::Shape("copy2d range overflows".into()))
    };
    need("copy2d src", src, end(s.src_offset, s.src_stride)?)?;
    need("copy2d dst", dst, end(s.dst_offset, s.dst_stride)?)
}

fn pool_geometry(op: &str, s: &crate::backend::PoolShape, n: usize) -> Result<()> {
    if s.rows == 0 || s.kv_heads == 0 || s.head_dim == 0 || s.heads % s.kv_heads != 0 {
        return Err(Error::Shape(format!("{op}: shape {s:?}")));
    }
    if n != s.rows {
        return Err(Error::Shape(format!(
            "{op}: {n} indices for {} rows",
            s.rows
        )));
    }
    Ok(())
}

/// `kv_scatter`: rows fit, every destination is inside the pools.
pub fn kv_scatter(
    k: usize,
    v: usize,
    k_pool: usize,
    v_pool: usize,
    dst: &[u32],
    s: &crate::backend::PoolShape,
) -> Result<()> {
    pool_geometry("kv_scatter", s, dst.len())?;
    if s.kv != crate::KvFormat::F32 {
        return Err(Error::Shape(format!(
            "kv_scatter: F32 pools only, not {}",
            s.kv
        )));
    }
    let row = product(&[s.kv_heads, s.head_dim])?;
    need("kv_scatter k", k, product(&[s.rows, row])?)?;
    need("kv_scatter v", v, product(&[s.rows, row])?)?;
    need("kv_scatter k_pool", k_pool, product(&[s.pool_rows, row])?)?;
    need("kv_scatter v_pool", v_pool, product(&[s.pool_rows, row])?)?;
    if let Some(d) = dst.iter().find(|&&d| d as usize >= s.pool_rows) {
        return Err(Error::Shape(format!(
            "kv_scatter: row {d} past pool of {}",
            s.pool_rows
        )));
    }
    Ok(())
}

/// `rope_cos_sin`: an even head dim and a table of a row per position.
pub fn rope_cos_sin(table: usize, rows: usize, head_dim: usize) -> Result<()> {
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(Error::Shape(format!("rope_cos_sin: head_dim {head_dim}")));
    }
    need("rope_cos_sin table", table, product(&[rows, head_dim])?)
}

/// `qk_norm_rope_kv`: buffers `[qkv, q_norm, k_norm, table, q_out, k_pool, v_pool]` fit, one
/// destination per row, each inside the pools.
pub fn qk_norm_rope_kv(
    lens: [usize; 7],
    dst: &[u32],
    s: &crate::backend::QkvRopeShape,
) -> Result<()> {
    let [qkv, q_norm, k_norm, table, q_out, k_pool, v_pool] = lens;
    if s.rows == 0 || s.heads == 0 || s.kv_heads == 0 || s.head_dim == 0 || s.head_dim % 2 != 0 {
        return Err(Error::Shape(format!("qk_norm_rope_kv: {s:?}")));
    }
    if dst.len() != s.rows {
        return Err(Error::Shape(format!(
            "qk_norm_rope_kv: {} destinations for {} rows",
            dst.len(),
            s.rows
        )));
    }
    let kv = product(&[s.kv_heads, s.head_dim])?;
    need("qk_norm_rope_kv qkv", qkv, product(&[s.rows, s.row()])?)?;
    need(
        "qk_norm_rope_kv q_norm",
        q_norm,
        product(&[s.heads, s.head_dim])?,
    )?;
    need("qk_norm_rope_kv k_norm", k_norm, kv)?;
    need(
        "qk_norm_rope_kv table",
        table,
        product(&[s.rows, s.head_dim])?,
    )?;
    need(
        "qk_norm_rope_kv q_out",
        q_out,
        product(&[s.rows, s.heads, s.head_dim])?,
    )?;
    s.kv.check_head_dim(s.head_dim)?;
    let pool = s
        .pool_slots()
        .ok_or_else(|| Error::Shape(format!("qk_norm_rope_kv: pool overflows {s:?}")))?;
    need("qk_norm_rope_kv k_pool", k_pool, pool)?;
    need("qk_norm_rope_kv v_pool", v_pool, pool)?;
    if let Some(d) = dst.iter().find(|&&d| d as usize >= s.pool_rows) {
        return Err(Error::Shape(format!(
            "qk_norm_rope_kv: row {d} past pool of {}",
            s.pool_rows
        )));
    }
    Ok(())
}

/// `attention_ranges`: buffers fit and every range is non-empty and inside the pools.
pub fn attention_ranges(
    q: usize,
    k_pool: usize,
    v_pool: usize,
    out: usize,
    ranges: &[(u32, u32)],
    s: &crate::backend::PoolShape,
) -> Result<()> {
    pool_geometry("attention_ranges", s, ranges.len())?;
    let qn = product(&[s.rows, s.heads, s.head_dim])?;
    need("attention_ranges q", q, qn)?;
    need("attention_ranges out", out, qn)?;
    s.kv.check_head_dim(s.head_dim)?;
    let pool = s
        .pool_slots()
        .ok_or_else(|| Error::Shape(format!("attention_ranges: pool overflows {s:?}")))?;
    need("attention_ranges k_pool", k_pool, pool)?;
    need("attention_ranges v_pool", v_pool, pool)?;
    for &(start, len) in ranges {
        if len == 0 || start as usize + len as usize > s.pool_rows {
            return Err(Error::Shape(format!(
                "attention_ranges: range {start}+{len} in a pool of {}",
                s.pool_rows
            )));
        }
    }
    Ok(())
}

/// `attention_causal_seqs`: a valid geometry, `starts` ascending from 0 to `tokens` with no
/// empty sequence, and buffers that fit.
pub fn attention_causal_seqs(
    q: usize,
    k: usize,
    v: usize,
    out: usize,
    starts: &[u32],
    s: &crate::backend::SeqsAttnShape,
) -> Result<()> {
    if s.tokens == 0 || s.kv_heads == 0 || s.head_dim == 0 || s.heads % s.kv_heads != 0 {
        return Err(Error::Shape(format!("attention_causal_seqs: {s:?}")));
    }
    if starts.len() < 2
        || starts[0] != 0
        || starts[starts.len() - 1] as usize != s.tokens
        || starts.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(Error::Shape(format!(
            "attention_causal_seqs: sequence starts {:?} for {} tokens",
            &starts[..starts.len().min(8)],
            s.tokens
        )));
    }
    let qn = product(&[s.tokens, s.heads, s.head_dim])?;
    let kn = product(&[s.tokens, s.kv_heads, s.head_dim])?;
    need("attention_causal_seqs q", q, qn)?;
    need("attention_causal_seqs out", out, qn)?;
    need("attention_causal_seqs k", k, kn)?;
    need("attention_causal_seqs v", v, kn)
}

/// `attention_prefix_seqs`: a valid geometry, sequences covering `0 .. tokens` in order, each
/// prefix ending at or before its sequence's start.
pub fn attention_prefix_seqs(
    q: usize,
    k: usize,
    v: usize,
    out: usize,
    seqs: &[crate::backend::PrefixSeq],
    s: &crate::backend::SeqsAttnShape,
) -> Result<()> {
    if s.tokens == 0 || s.kv_heads == 0 || s.head_dim == 0 || s.heads % s.kv_heads != 0 {
        return Err(Error::Shape(format!("attention_prefix_seqs: {s:?}")));
    }
    let mut at = 0u32;
    for (i, sq) in seqs.iter().enumerate() {
        let prefix_end = u64::from(sq.prefix_start) + u64::from(sq.prefix_len);
        if sq.start != at || sq.end <= sq.start || prefix_end > u64::from(sq.start) {
            return Err(Error::Shape(format!(
                "attention_prefix_seqs: sequence {i} {sq:?} (expected to start at {at}, after its prefix)"
            )));
        }
        at = sq.end;
    }
    if at as usize != s.tokens {
        return Err(Error::Shape(format!(
            "attention_prefix_seqs: sequences end at {at}, {} tokens",
            s.tokens
        )));
    }
    let qn = product(&[s.tokens, s.heads, s.head_dim])?;
    let kn = product(&[s.tokens, s.kv_heads, s.head_dim])?;
    need("attention_prefix_seqs q", q, qn)?;
    need("attention_prefix_seqs out", out, qn)?;
    need("attention_prefix_seqs k", k, kn)?;
    need("attention_prefix_seqs v", v, kn)
}

/// `im2col_3x3s2`: the NHWC input and the patch matrix fit their buffers.
pub fn im2col_3x3s2(x: usize, y: usize, s: &crate::backend::Im2colShape) -> Result<()> {
    if s.images == 0 || s.h == 0 || s.w == 0 || s.c == 0 {
        return Err(Error::Shape(format!("im2col_3x3s2: empty shape {s:?}")));
    }
    let n_in = product(&[s.images, s.h, s.w, s.c])?;
    let n_out = product(&[s.images, s.out_h(), s.out_w(), 9, s.c])?;
    need("im2col_3x3s2 x", x, n_in)?;
    need("im2col_3x3s2 y", y, n_out)
}

/// `conv2d_f16`: a [`conv2d`] whose weight is packed two values per element, with channels per
/// group in eights.
pub fn conv2d_f16(
    x: usize,
    weight: usize,
    bias: Option<usize>,
    y: usize,
    s: &crate::backend::Conv2dShape,
) -> Result<()> {
    conv2d(x, s.weight_len(), bias, y, s)?;
    let (gin, gout) = (s.c_in / s.groups, s.c_out / s.groups);
    if gin % 8 != 0 || (s.groups > 1 && gout % 4 != 0) {
        return Err(Error::Shape(format!("conv2d_f16: channels per group: {s:?}")));
    }
    if weight < s.weight_len() / 2 {
        return Err(Error::Shape(format!("conv2d_f16: {weight} packed values for {s:?}")));
    }
    Ok(())
}

/// `conv2d`: a non-empty output, whole groups, and buffers that hold the shape.
pub fn conv2d(
    x: usize,
    weight: usize,
    bias: Option<usize>,
    y: usize,
    s: &crate::backend::Conv2dShape,
) -> Result<()> {
    if s.images == 0
        || s.c_in == 0
        || s.c_out == 0
        || s.stride.contains(&0)
        || s.kernel.contains(&0)
    {
        return Err(Error::Shape(format!("conv2d: empty shape {s:?}")));
    }
    if s.groups == 0 || s.c_in % s.groups != 0 || s.c_out % s.groups != 0 {
        return Err(Error::Shape(format!(
            "conv2d: channels do not split into the groups: {s:?}"
        )));
    }
    if s.out_h() == 0 || s.out_w() == 0 {
        return Err(Error::Shape(format!(
            "conv2d: kernel larger than the padded input: {s:?}"
        )));
    }
    need("conv2d x", x, product(&[s.images, s.h, s.w, s.c_in])?)?;
    need(
        "conv2d weight",
        weight,
        product(&[s.c_out, s.kernel[0], s.kernel[1], s.c_in / s.groups])?,
    )?;
    if let Some(b) = bias {
        need("conv2d bias", b, s.c_out)?;
    }
    need(
        "conv2d y",
        y,
        product(&[s.images, s.out_h(), s.out_w(), s.c_out])?,
    )
}

/// `max_pool2d`: a depthwise window whose output is not empty.
pub fn max_pool2d(x: usize, y: usize, s: &crate::backend::Conv2dShape) -> Result<()> {
    if s.c_in != s.c_out || s.groups != s.c_in {
        return Err(Error::Shape(format!("max_pool2d: not depthwise: {s:?}")));
    }
    conv2d(x, s.weight_len(), None, y, s)
}

/// `upsample_bilinear`: non-empty, and both buffers hold their images.
pub fn upsample_bilinear(x: usize, y: usize, s: &crate::backend::UpsampleShape) -> Result<()> {
    if s.images == 0 || s.h == 0 || s.w == 0 || s.c == 0 || s.scale == 0 {
        return Err(Error::Shape(format!(
            "upsample_bilinear: empty shape {s:?}"
        )));
    }
    need(
        "upsample_bilinear x",
        x,
        product(&[s.images, s.h, s.w, s.c])?,
    )?;
    need(
        "upsample_bilinear y",
        y,
        product(&[s.images, s.h, s.scale, s.w, s.scale, s.c])?,
    )
}

/// `deform_sample`: channels split into the groups and every buffer holds the map.
pub fn deform_sample(
    x: usize,
    offsets: usize,
    y: usize,
    s: &crate::backend::DeformShape,
) -> Result<()> {
    if s.h == 0 || s.w == 0 || s.c == 0 || s.groups == 0 || s.c % s.groups != 0 {
        return Err(Error::Shape(format!("deform_sample: bad shape {s:?}")));
    }
    need("deform_sample x", x, product(&[s.h, s.w, s.c])?)?;
    need(
        "deform_sample offsets",
        offsets,
        product(&[s.h, s.w, 27, s.groups])?,
    )?;
    need("deform_sample y", y, product(&[s.h, s.w, s.c, 9])?)
}

/// `activate`: `n` values in both buffers.
pub fn activate(x: usize, y: usize, n: usize) -> Result<()> {
    if n == 0 {
        return Err(Error::Shape("activate: nothing to do".into()));
    }
    need("activate x", x, n)?;
    need("activate y", y, n)
}

/// `transpose_heads`: `rows` rows of `a * b` heads of `dim` values in both buffers.
pub fn transpose_heads(
    x: usize,
    y: usize,
    rows: usize,
    a: usize,
    b: usize,
    dim: usize,
) -> Result<()> {
    let n = product(&[rows, a, b, dim])?;
    need("transpose_heads x", x, n)?;
    need("transpose_heads y", y, n)
}

pub fn dyn_conv(x: usize, base: usize, delta: usize, out: usize, s: &DynConvShape) -> Result<()> {
    if s.block != 0 && s.rows % s.block != 0 {
        return Err(Error::Shape(format!(
            "dyn_conv: {} rows in blocks of {}",
            s.rows, s.block
        )));
    }
    if s.rows == 0 || s.group == 0 || !s.channels.is_multiple_of(s.group) || s.side > 1 {
        return Err(Error::Shape(format!("dyn_conv: bad shape {s:?}")));
    }
    let n = product(&[s.rows, s.channels])?;
    need("dyn_conv x", x, n)?;
    need("dyn_conv out", out, n)?;
    need("dyn_conv base", base, 4 * s.channels)?;
    need(
        "dyn_conv delta",
        delta,
        product(&[s.rows, 4, s.channels / s.group])?,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_block(
    q: usize,
    k_ctx: usize,
    v_ctx: usize,
    k_blk: usize,
    v_blk: usize,
    out: usize,
    s: &BlockAttnShape,
) -> Result<()> {
    if s.tokens == 0 || s.heads == 0 || s.kv_heads == 0 || s.head_dim == 0 || s.ring == 0 {
        return Err(Error::Shape(format!(
            "attention_block dims must be non-zero: {s:?}"
        )));
    }
    if !s.heads.is_multiple_of(s.kv_heads)
        || s.tokens > s.window
        || s.ctx_lo > s.pos0
        || s.pos0 - s.ctx_lo > s.ring
    {
        return Err(Error::Shape(format!("attention_block: bad shape {s:?}")));
    }
    let q_len = product(&[s.tokens, s.heads, s.head_dim])?;
    let ctx = product(&[s.ring, s.kv_heads, s.head_dim])?;
    let blk = product(&[s.tokens, s.kv_heads, s.head_dim])?;
    need("attention_block q", q, q_len)?;
    need("attention_block k_ctx", k_ctx, ctx)?;
    need("attention_block v_ctx", v_ctx, ctx)?;
    need("attention_block k_blk", k_blk, blk)?;
    need("attention_block v_blk", v_blk, blk)?;
    need("attention_block out", out, q_len)
}

pub fn prev_gate(packed: usize, bias: usize, out: usize, s: &PrevGateShape) -> Result<()> {
    if s.rows == 0 || s.rank == 0 || s.block == 0 || !s.rows.is_multiple_of(s.block) {
        return Err(Error::Shape(format!("prev_gate: bad shape {s:?}")));
    }
    need("prev_gate packed", packed, product(&[s.rows, 3, s.rank])?)?;
    need("prev_gate bias", bias, s.rank)?;
    need("prev_gate out", out, product(&[s.rows, s.rank])?)
}

pub fn rms_residual(x: usize, delta: usize, rms: usize, s: &RmsResidualShape) -> Result<()> {
    if s.rows == 0 || s.cols == 0 || s.block == 0 || !s.rows.is_multiple_of(s.block) {
        return Err(Error::Shape(format!("rms_residual_add: bad shape {s:?}")));
    }
    let n = product(&[s.rows, s.cols])?;
    need("rms_residual_add x", x, n)?;
    need("rms_residual_add delta", delta, n)?;
    need("rms_residual_add rms", rms, s.rows)
}

/// Converts a dimension for a C ABI that takes `int`.
pub fn to_i32(what: &str, v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::Shape(format!("{what}={v} exceeds i32 range")))
}

pub fn concat_cols(
    a: usize,
    b: usize,
    out: usize,
    rows: usize,
    a_cols: usize,
    b_cols: usize,
) -> Result<()> {
    need("concat_cols a", a, rows * a_cols)?;
    need("concat_cols b", b, rows * b_cols)?;
    need("concat_cols out", out, rows * (a_cols + b_cols))
}

pub fn split_cols(
    src: usize,
    rows: usize,
    src_cols: usize,
    outs: &[(usize, usize, usize)],
) -> Result<()> {
    need("split_cols src", src, rows * src_cols)?;
    for &(len, off, cols) in outs {
        if off + cols > src_cols {
            return Err(Error::Shape(format!(
                "split_cols: columns {off}+{cols} past {src_cols}"
            )));
        }
        need("split_cols out", len, rows * cols)?;
    }
    Ok(())
}

pub fn swiglu(
    src: usize,
    rows: usize,
    src_cols: usize,
    gate: usize,
    up: usize,
    width: usize,
    out: usize,
) -> Result<()> {
    if gate + width > src_cols || up + width > src_cols {
        return Err(Error::Shape(format!(
            "swiglu: gate {gate} / up {up} + {width} past {src_cols}"
        )));
    }
    need("swiglu src", src, rows * src_cols)?;
    need("swiglu out", out, rows * width)
}

/// Largest k supported by `top_k` (sampling needs a few dozen candidates at most).
pub const TOP_K_MAX: usize = 256;

pub fn rms_norm_groups(
    x: usize,
    weight: usize,
    y: usize,
    rows: usize,
    groups: usize,
    dim: usize,
) -> Result<()> {
    if rows == 0 || groups == 0 || dim == 0 {
        return Err(Error::Shape(format!(
            "rms_norm_groups dims must be non-zero: rows={rows} groups={groups} dim={dim}"
        )));
    }
    let total = product(&[rows, groups, dim])?;
    need("rms_norm_groups x", x, total)?;
    need("rms_norm_groups weight", weight, product(&[groups, dim])?)?;
    need("rms_norm_groups y", y, total)
}

/// Rows of `streams` streams of `dim`: the shared extent rules of the hyper-connection ops.
fn streams(what: &str, rows: usize, streams: usize, dim: usize) -> Result<usize> {
    if rows == 0 || streams == 0 || dim == 0 {
        return Err(Error::Shape(format!(
            "{what} dims must be non-zero: rows={rows} streams={streams} dim={dim}"
        )));
    }
    product(&[rows, streams, dim])
}

pub fn hc_mix(xn: usize, gate: usize, out: usize, rows: usize, s: usize, dim: usize) -> Result<()> {
    let wide = streams("hc_mix", rows, s, dim)?;
    need("hc_mix xn", xn, wide)?;
    need("hc_mix gate", gate, wide)?;
    need("hc_mix out", out, product(&[rows, dim])?)
}

/// [`crate::Backend::hc_lo`]: `r`, `xn` of `[rows, wide]`, `norm` of `[wide]`, `down` and `inject`
/// reading `wide` columns. `inject` is `(view, view slots, inj slots)`.
#[allow(clippy::too_many_arguments)]
pub fn hc_lo<B>(
    r: usize,
    norm: usize,
    down: &WeightView<'_, B>,
    down_slots: usize,
    inject: Option<(&WeightView<'_, B>, usize, usize)>,
    combine: Option<(usize, usize, HcCombineShape)>,
    xn: usize,
    lo: usize,
    s: &HcPreShape,
) -> Result<()> {
    let wide = streams("hc_lo", s.rows, s.streams, s.dim)?;
    need("hc_lo r", r, wide)?;
    if let Some((y, inj, c)) = combine {
        hc_combine(r, y, inj, &c)?;
    }
    need("hc_lo norm", norm, s.wide())?;
    for (what, w) in [("down", Some(down)), ("inject", inject.map(|i| i.0))] {
        if let Some(w) = w {
            if w.k != s.wide() {
                return Err(Error::Shape(format!(
                    "hc_lo {what} reads {} columns, the residual has {}",
                    w.k,
                    s.wide()
                )));
            }
        }
    }
    linear(xn, down, down_slots, lo, s.rows)?;
    if let Some((w, slots, inj)) = inject {
        linear(xn, w, slots, inj, s.rows)?;
    }
    need("hc_lo xn", xn, wide)
}

/// [`crate::Backend::hc_mix_up`]: `up` maps a `lo` row to a `wide` gate row.
pub fn hc_mix_up<B>(
    xn: usize,
    lo: usize,
    up: &WeightView<'_, B>,
    up_slots: usize,
    gate: usize,
    h: usize,
    s: &HcPreShape,
) -> Result<()> {
    let wide = streams("hc_mix_up", s.rows, s.streams, s.dim)?;
    if up.rows != s.wide() {
        return Err(Error::Shape(format!(
            "hc_mix_up: up has {} rows, the residual is {} wide",
            up.rows,
            s.wide()
        )));
    }
    linear(lo, up, up_slots, gate, s.rows)?;
    need("hc_mix_up xn", xn, wide)?;
    need("hc_mix_up h", h, product(&[s.rows, s.dim])?)
}

pub fn hc_combine(res: usize, y: usize, inject: usize, s: &HcCombineShape) -> Result<()> {
    let wide = streams("hc_combine", s.rows, s.streams, s.dim)?;
    if s.inject_col + s.streams > s.inject_ld {
        return Err(Error::Shape(format!(
            "hc_combine: inject columns {}+{} past its row of {}",
            s.inject_col, s.streams, s.inject_ld
        )));
    }
    need("hc_combine res", res, wide)?;
    need("hc_combine y", y, product(&[s.rows, s.dim])?)?;
    need(
        "hc_combine inject",
        inject,
        product(&[s.rows - 1, s.inject_ld])? + s.inject_col + s.streams,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn ple_gate(
    key_n: usize,
    q_n: usize,
    value: usize,
    out: usize,
    rows: usize,
    s: usize,
    dim: usize,
) -> Result<()> {
    let wide = streams("ple_gate", rows, s, dim)?;
    need("ple_gate key_n", key_n, wide)?;
    need("ple_gate q_n", q_n, wide)?;
    need("ple_gate value", value, product(&[rows, dim])?)?;
    need("ple_gate out", out, wide)
}

/// [`crate::Backend::ple_mix`]: `key_gv`, `r`, `xn`, `q_scratch` of `[rows, s, dim]`, `value` of
/// `[rows, dim]`, the three norm weights of `[s, dim]`.
#[allow(clippy::too_many_arguments)]
pub fn ple_mix(
    key_gv: usize,
    r: usize,
    value: usize,
    norms: [usize; 3],
    xn: usize,
    q_scratch: usize,
    rows: usize,
    s: usize,
    dim: usize,
) -> Result<()> {
    ple_gate(key_gv, q_scratch, value, key_gv, rows, s, dim)?;
    for (n, what) in norms.into_iter().zip(["norm_key", "norm_query", "norm_conv"]) {
        need(&format!("ple_mix {what}"), n, product(&[s, dim])?)?;
    }
    let wide = product(&[rows, s, dim])?;
    need("ple_mix r", r, wide)?;
    need("ple_mix xn", xn, wide)
}

pub fn conv1d_dilated(
    x: usize,
    weight: usize,
    state: usize,
    out: usize,
    s: &DilatedConvShape,
) -> Result<()> {
    if s.tokens == 0 || s.channels == 0 || s.width < 2 || s.dilation == 0 {
        return Err(Error::Shape(format!(
            "conv1d_dilated needs tokens, channels, dilation > 0 and width >= 2: {s:?}"
        )));
    }
    let rows = product(&[s.tokens, s.channels])?;
    need("conv1d_dilated x", x, rows)?;
    need(
        "conv1d_dilated weight",
        weight,
        product(&[s.width, s.channels])?,
    )?;
    need(
        "conv1d_dilated state",
        state,
        product(&[s.state_rows(), s.channels])?,
    )?;
    need("conv1d_dilated out", out, rows)
}

/// One part of `norm_rope`: `x` holds `tokens` rows of `x_ld` with the part's columns inside,
/// the norm weight a head's width, `y` the part's rows from `y_offset` on.
pub fn norm_rope_part<Buf>(
    x: usize,
    norm: Option<usize>,
    y: usize,
    p: &NormRopePart<'_, '_, Buf>,
    s: &NormRopeShape,
) -> Result<()> {
    let w = product(&[p.heads, p.head_dim])?;
    if s.tokens == 0 || w == 0 || p.x_col.checked_add(w).is_none_or(|end| end > p.x_ld) {
        return Err(Error::Shape(format!(
            "norm_rope: {} heads x {} at column {} of rows of {}, {} tokens",
            p.heads, p.head_dim, p.x_col, p.x_ld, s.tokens
        )));
    }
    if p.rope {
        rope(usize::MAX, &s.rope(p.heads, p.head_dim))?;
    }
    need(
        "norm_rope x",
        x,
        product(&[s.tokens - 1, p.x_ld])? + p.x_col + w,
    )?;
    if let Some(n) = norm {
        need("norm_rope weight", n, p.head_dim)?;
    }
    need("norm_rope y", y, product(&[s.tokens, w])? + p.y_offset)
}

pub fn row_gate(x: usize, gate: usize, s: &RowGateShape) -> Result<()> {
    if s.rows == 0 || s.dim == 0 {
        return Err(Error::Shape(format!(
            "sigmoid_scale_rows dims must be non-zero: {s:?}"
        )));
    }
    need("sigmoid_scale_rows x", x, product(&[s.rows, s.dim])?)?;
    need(
        "sigmoid_scale_rows gate",
        gate,
        product(&[s.rows - 1, s.gate_stride])? + s.gate_offset + 1,
    )
}

/// Largest top-k `moe_route` serves (kernels keep the selection in registers).
pub const MOE_K_MAX: usize = 32;

pub fn moe_route(
    logits: usize,
    ids: usize,
    weights: usize,
    counts: Option<usize>,
    s: &MoeRouteShape,
) -> Result<()> {
    if s.rows == 0 || s.k == 0 || s.k > MOE_K_MAX || s.k > s.experts || s.experts > s.row_len {
        return Err(Error::Shape(format!(
            "moe_route needs 0 < k <= min(experts, {MOE_K_MAX}) and experts <= row_len: {s:?}"
        )));
    }
    need("moe_route logits", logits, product(&[s.rows, s.row_len])?)?;
    need("moe_route ids", ids, product(&[s.rows, s.k])?)?;
    need("moe_route weights", weights, product(&[s.rows, s.k])?)?;
    if let Some(c) = counts {
        need("moe_route counts", c, s.experts)?;
    }
    Ok(())
}

/// An expert bank's geometry against its buffers (`records`, `slots`, `map` in f32 slots).
pub fn expert_bank<B>(
    bank: &ExpertBank<'_, B>,
    records: usize,
    slots: usize,
    map: usize,
) -> Result<()> {
    let (w, h) = (bank.width(), bank.hidden());
    let parts = [
        ("gate", &bank.gate, w, h),
        ("up", &bank.up, w, h),
        ("down", &bank.down, h, w),
    ];
    for (name, m, rows, k) in parts {
        if (m.rows, m.k) != (rows, k) {
            return Err(Error::Shape(format!(
                "expert {name} is [{},{}], expected [{rows},{k}]",
                m.rows, m.k
            )));
        }
        m.format.check_shape(m.rows, m.k)?;
        let end = m.offset + m.format.payload_bytes(m.rows, m.k);
        if end > bank.record_bytes {
            return Err(Error::Shape(format!(
                "expert {name} ends at byte {end}, past the {}-byte record",
                bank.record_bytes
            )));
        }
    }
    if bank.experts == 0
        || bank.held == 0
        || bank.held > bank.experts
        || !bank.record_bytes.is_multiple_of(16)
        || !bank.slot_bytes.is_multiple_of(16)
        || bank.slot_bytes < bank.record_bytes
    {
        return Err(Error::Shape(format!(
            "expert bank needs experts > 0, 16-byte records and slots at least a record: \
             {} x {} bytes, slots of {}",
            bank.experts, bank.record_bytes, bank.slot_bytes
        )));
    }
    need(
        "expert records",
        records,
        product(&[bank.held, bank.record_bytes])? / 4,
    )?;
    need(
        "expert slots",
        slots,
        product(&[bank.slot_count, bank.slot_bytes])? / 4,
    )?;
    need("expert map", map, bank.experts)
}

#[allow(clippy::too_many_arguments)]
pub fn moe_experts<B>(
    x: usize,
    ids: usize,
    weights: usize,
    bank: &ExpertBank<'_, B>,
    bank_bufs: (usize, usize, usize),
    y: usize,
    rows: usize,
    k: usize,
) -> Result<()> {
    if rows == 0 || k == 0 || k > MOE_K_MAX {
        return Err(Error::Shape(format!(
            "moe_experts needs rows > 0 and 0 < k <= {MOE_K_MAX}: rows={rows} k={k}"
        )));
    }
    expert_bank(bank, bank_bufs.0, bank_bufs.1, bank_bufs.2)?;
    let wide = product(&[rows, bank.hidden()])?;
    need("moe_experts x", x, wide)?;
    need("moe_experts ids", ids, product(&[rows, k])?)?;
    need("moe_experts weights", weights, product(&[rows, k])?)?;
    need("moe_experts y", y, wide)
}

/// f32 slots a strided cache needs for `rows` rows of `dim` elements (`bf16`: two per slot).
fn strided_slots(
    what: &str,
    rows: usize,
    dim: usize,
    offset: usize,
    stride: usize,
    bf16: bool,
) -> Result<usize> {
    if stride < dim {
        return Err(Error::Shape(format!(
            "{what}: row stride {stride} is below the row width {dim}"
        )));
    }
    let elems = match rows {
        0 => 0,
        _ => product(&[rows - 1, stride])?
            .checked_add(offset)
            .and_then(|e| e.checked_add(dim))
            .ok_or_else(|| Error::Shape(format!("{what}: extent overflows")))?,
    };
    Ok(if bf16 { elems.div_ceil(2) } else { elems })
}

pub fn qsa_pool(
    raw: usize,
    weight: usize,
    positions: Option<usize>,
    pooled: usize,
    s: &QsaPoolShape,
) -> Result<()> {
    if s.ratio == 0 || s.dim == 0 {
        return Err(Error::Shape(format!(
            "qsa_pool dims must be non-zero: {s:?}"
        )));
    }
    if s.blocks == 0 {
        // Nothing to pool (a graph step that completes no block this time).
        return need("qsa_pool weight", weight, s.dim);
    }
    if s.rotary_dim > s.dim || !s.rotary_dim.is_multiple_of(2) {
        return Err(Error::Shape(format!(
            "qsa_pool rotary_dim must be even and <= dim: {s:?}"
        )));
    }
    let end = s.block0 + s.blocks;
    let raw_rows = product(&[end, s.ratio])?;
    let raw_need = strided_slots(
        "qsa_pool raw",
        raw_rows,
        s.dim,
        s.raw_offset,
        s.raw_stride,
        s.bf16,
    )?;
    need("qsa_pool raw", raw, raw_need)?;
    need("qsa_pool weight", weight, s.dim)?;
    let pooled_need = strided_slots(
        "qsa_pool pooled",
        end,
        s.dim,
        s.pooled_offset,
        s.pooled_stride,
        s.bf16,
    )?;
    need("qsa_pool pooled", pooled, pooled_need)?;
    match positions {
        Some(len) => {
            if s.axes == 0 {
                return Err(Error::Shape(format!(
                    "qsa_pool positions need axes > 0: {s:?}"
                )));
            }
            need("qsa_pool positions", len, product(&[s.axes, s.blocks])?)
        }
        None => {
            let first = (s.block0 * s.ratio) as i128 + i128::from(s.pos_delta);
            let last = ((end - 1) * s.ratio) as i128 + i128::from(s.pos_delta);
            if first < 0 || last > i128::from(i32::MAX) {
                return Err(Error::Shape(format!(
                    "qsa_pool positions {first}..={last} leave 0..=i32::MAX: {s:?}"
                )));
            }
            Ok(())
        }
    }
}

/// `qsa_pool` reading its raw rows from the pooled buffer: block `b`'s pooled key must land on its
/// own last raw row (`raw_offset + (b·ratio + ratio − 1)·raw_stride`), so no block overwrites raw
/// rows another block reads, and a block reads its rows before it writes (one column per thread).
pub fn qsa_pool_in_place(s: &QsaPoolShape) -> Result<()> {
    let last_row = s
        .ratio
        .checked_sub(1)
        .and_then(|r| r.checked_mul(s.raw_stride))
        .and_then(|o| o.checked_add(s.raw_offset));
    if s.pooled_stride != s.ratio.saturating_mul(s.raw_stride) || Some(s.pooled_offset) != last_row {
        return Err(Error::Shape(format!(
            "qsa_pool in place needs each pooled key on its block's last raw row: {s:?}"
        )));
    }
    Ok(())
}

pub fn store_rows_bf16(src: usize, dst: usize, s: &StoreRowsShape) -> Result<()> {
    if s.rows == 0 || s.dim == 0 {
        return Err(Error::Shape(format!(
            "store_rows_bf16 dims must be non-zero: {s:?}"
        )));
    }
    need("store_rows_bf16 src", src, product(&[s.rows, s.dim])?)?;
    let rows = s
        .row0
        .checked_add(s.rows)
        .ok_or_else(|| Error::Shape(format!("store_rows_bf16 rows overflow: {s:?}")))?;
    let slots = strided_slots("store_rows_bf16 dst", rows, s.dim, s.offset, s.stride, true)?;
    need("store_rows_bf16 dst", dst, slots)
}

#[allow(clippy::too_many_arguments)]
pub fn kv_gather(
    k: usize,
    v: usize,
    k_far: usize,
    v_far: usize,
    sel: usize,
    k_out: usize,
    v_out: usize,
    sel_out: usize,
    s: &KvGatherShape,
) -> Result<()> {
    if s.tokens == 0 || s.sel_len == 0 || s.row_slots == 0 || s.split > s.rows {
        return Err(Error::Shape(format!("kv_gather: {s:?}")));
    }
    let cache = product(&[s.rows, s.row_slots])?;
    need("kv_gather k", k, cache)?;
    need("kv_gather v", v, cache)?;
    let far = product(&[s.split, s.row_slots])?;
    need("kv_gather k_far", k_far, far)?;
    need("kv_gather v_far", v_far, far)?;
    let n = product(&[s.tokens, s.sel_len])?;
    need("kv_gather sel", sel, n)?;
    need("kv_gather sel_out", sel_out, n)?;
    let out = product(&[n, s.row_slots])?;
    need("kv_gather k_out", k_out, out)?;
    need("kv_gather v_out", v_out, out)
}

#[allow(clippy::too_many_arguments)]
pub fn ple_embed(
    table: usize,
    lut: usize,
    ctl: usize,
    ids: usize,
    ids_offset: usize,
    hist_in: usize,
    hist_out: usize,
    out: usize,
    s: &PleEmbedShape,
) -> Result<()> {
    let bad = |why: &str| Err(Error::Shape(format!("ple_embed {why}: {s:?}")));
    if s.tokens == 0 || s.heads_per_ngram == 0 || s.shards == 0 || s.shard_rows == 0 {
        return bad("dims must be non-zero");
    }
    if s.row_dim == 0 || !s.row_dim.is_multiple_of(16) {
        return bad("row_dim must be a non-zero multiple of 16");
    }
    if s.row_bytes != s.row_dim / 2 + s.row_dim / 16 {
        return bad("row_bytes must be row_dim / 2 + row_dim / 16");
    }
    if s.rows_per_page == 0 || s.rows_per_page * s.row_bytes > PleEmbedShape::PAGE {
        return bad("rows_per_page rows must fit a 4096-byte page");
    }
    if s.shards > 1 && s.shard_stride < s.shard_page_bytes() {
        return bad("shards overlap (shard_stride below their pages)");
    }
    let rows = product(&[s.shards, s.shard_rows])?;
    if rows > 1 << 32 {
        return bad("more rows than the u32 row domain");
    }
    let table_bytes = if s.page_map_bytes > 0 {
        if s.page_map_bytes < s.table_pages() * 4
            || !s.page_map_bytes.is_multiple_of(PleEmbedShape::PAGE)
        {
            return bad("page_map_bytes must hold an entry per page, in whole 4096-byte pages");
        }
        if s.cache_pages == 0 || s.cache_pages >= PleEmbedShape::ABSENT as usize {
            return bad("a paged table needs 1..u32::MAX cache slots");
        }
        product(&[s.cache_pages, PleEmbedShape::PAGE])? + s.page_map_bytes
    } else {
        let last = s.shard_rows - 1;
        product(&[s.shards - 1, s.shard_stride])?
            + (last / s.rows_per_page) * PleEmbedShape::PAGE
            + (last % s.rows_per_page + 1) * s.row_bytes
    };
    need("ple_embed table", table, table_bytes.div_ceil(4))?;
    need("ple_embed lut", lut, product(&[s.shards, 127, 16])?)?;
    need("ple_embed ctl", ctl, (3 + 2 * s.heads()) * 2)?;
    let ids_end = ids_offset
        .checked_add(s.tokens)
        .ok_or_else(|| Error::Shape("ple_embed ids offset overflows".into()))?;
    need("ple_embed ids", ids, ids_end)?;
    need("ple_embed hist_in", hist_in, 2)?;
    need("ple_embed hist_out", hist_out, 2)?;
    need("ple_embed out", out, product(&[s.tokens, s.width()])?)
}

pub fn qsa_select(
    q: usize,
    pooled: usize,
    sel: usize,
    scratch: usize,
    s: &QsaSelectShape,
) -> Result<()> {
    if s.tokens == 0 || s.heads == 0 || s.dim == 0 || s.ratio == 0 {
        return Err(Error::Shape(format!(
            "qsa_select dims must be non-zero: {s:?}"
        )));
    }
    if s.budget == 0 || !s.budget.is_multiple_of(s.ratio) {
        return Err(Error::Shape(format!(
            "qsa_select budget must be a non-zero multiple of the ratio: {s:?}"
        )));
    }
    let blocks = s.complete_blocks(s.tokens - 1);
    need("qsa_select q", q, product(&[s.tokens, s.heads, s.dim])?)?;
    let pooled_need = strided_slots(
        "qsa_select pooled",
        blocks,
        s.dim,
        s.pooled_offset,
        s.pooled_stride,
        s.bf16,
    )?;
    need("qsa_select pooled", pooled, pooled_need)?;
    need("qsa_select sel", sel, product(&[s.tokens, s.sel_len()])?)?;
    need("qsa_select scratch", scratch, product(&[s.tokens, blocks])?)
}

#[allow(clippy::too_many_arguments)]
pub fn attention_sparse(
    q: usize,
    k: usize,
    v: usize,
    sel: usize,
    sel_len: usize,
    out: usize,
    s: &AttnShape,
) -> Result<()> {
    attention(q, k, v, out, s)?;
    if sel_len == 0 {
        return Err(Error::Shape(
            "attention_sparse sel_len must be non-zero".into(),
        ));
    }
    need("attention_sparse sel", sel, product(&[s.tokens, sel_len])?)
}

pub fn top_k(x: usize, rows: usize, row_len: usize, limit: usize, k: usize) -> Result<()> {
    if limit > row_len || k == 0 || k > TOP_K_MAX {
        return Err(Error::Shape(format!(
            "top_k: k {k} (max {TOP_K_MAX}), limit {limit}, row_len {row_len}"
        )));
    }
    need("top_k input", x, rows * row_len)
}

/// Most ids one `log_softmax_gather` call reads per row (System One scores at most ten levels or
/// 26 options).
pub const GATHER_MAX: usize = 256;

pub fn log_softmax_gather(
    x: usize,
    rows: usize,
    row_len: usize,
    limit: usize,
    ids: usize,
) -> Result<()> {
    if limit == 0 || limit > row_len || ids == 0 || ids > GATHER_MAX {
        return Err(Error::Shape(format!(
            "log_softmax_gather: {ids} ids (1..={GATHER_MAX}), limit {limit}, row_len {row_len}"
        )));
    }
    need("log_softmax_gather input", x, rows * row_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_rejects_short_buffers() {
        assert!(matmul(6, 12, 8, 2, 4, 3).is_ok());
        assert!(matmul(5, 12, 8, 2, 4, 3).is_err());
        assert!(matmul(6, 12, 8, 0, 4, 3).is_err());
    }

    #[test]
    fn attention_requires_grouping() {
        let s = AttnShape {
            tokens: 1,
            heads: 6,
            kv_heads: 4,
            head_dim: 8,
            pos0: 0,
            kv: KvFormat::F32,
        };
        assert!(attention(48, 32, 32, 48, &s).is_err());
    }

    #[test]
    fn quantized_caches_are_sized_by_format() {
        let s = AttnShape {
            tokens: 2,
            heads: 4,
            kv_heads: 2,
            head_dim: 256,
            pos0: 3,
            kv: KvFormat::Nvfp4,
        };
        // 5 positions x 2 heads x 36 slots.
        assert!(attention(2048, 360, 360, 2048, &s).is_ok());
        assert!(attention(2048, 359, 360, 2048, &s).is_err());
        let odd = AttnShape { head_dim: 96, ..s };
        assert!(attention(1 << 20, 1 << 20, 1 << 20, 1 << 20, &odd).is_err());
        let st = KvStoreShape {
            tokens: 2,
            kv_heads: 2,
            head_dim: 64,
            pos0: 3,
            format: KvFormat::Fp8,
        };
        // 5 positions x 2 heads x 20 slots (68 bytes padded to 80).
        assert!(kv_store(256, 256, 200, 200, &st).is_ok());
        assert!(kv_store(256, 256, 199, 200, &st).is_err());
    }

    #[test]
    fn copy_checks_destination_end() {
        assert!(copy(4, 0, 10, 6, 4).is_ok());
        assert!(copy(4, 0, 10, 7, 4).is_err());
        assert!(copy(4, 0, 10, usize::MAX, 4).is_err());
        assert!(copy(6, 2, 10, 0, 4).is_ok());
        assert!(copy(6, 3, 10, 0, 4).is_err());
    }
}
