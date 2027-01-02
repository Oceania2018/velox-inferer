//! A `Backend` wrapper that synchronizes after every op and accumulates wall time per op, for
//! `velox generate --profile-ops`. Synchronizing serializes the GPU, so totals are slightly
//! higher than unprofiled runs; the breakdown is what matters.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::Instant;

use velox_core::backend::{
    ActQuant, AttnShape, Backend, BackendKind, BlockAttnShape, ConvShape, Copy2dShape,
    DilatedConvShape, DynConvShape, ExpertBank, FullAttnShape, GdnShape, GeluKind, HcCombineShape,
    HcPreShape, KvStoreShape, LinearDst, MoeRouteShape, NormKind, NormRopePart, NormRopeShape,
    PleEmbedShape, PrevGateShape, QsaPoolShape, QsaSelectShape, RmsResidualShape, RopePosShape,
    RopeShape, RowGateShape, StoreRowsShape, WeightView, KvGatherShape,
};
use velox_core::{DeviceProfile, Op, Result, StateFormat};

pub struct Profiled<B: Backend> {
    pub inner: B,
    times: RefCell<BTreeMap<String, (f64, u64)>>,
}

impl<B: Backend> Profiled<B> {
    pub fn new(inner: B) -> Self {
        Profiled {
            inner,
            times: RefCell::new(BTreeMap::new()),
        }
    }

    fn time<T>(&self, name: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let t0 = Instant::now();
        let r = f()?;
        self.inner.synchronize()?;
        let mut m = self.times.borrow_mut();
        let e = m.entry(name.to_string()).or_insert((0.0, 0));
        e.0 += t0.elapsed().as_secs_f64();
        e.1 += 1;
        Ok(r)
    }

    pub fn report(&self) -> String {
        let m = self.times.borrow();
        let total: f64 = m.values().map(|v| v.0).sum();
        let mut rows: Vec<_> = m.iter().collect();
        rows.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        let mut s = format!("op breakdown (synchronized), total {total:.2}s\n");
        for (name, (t, n)) in rows {
            s.push_str(&format!(
                "  {name:<28} {t:>8.3}s {:>5.1}%  {n:>7} calls\n",
                100.0 * t / total.max(1e-12)
            ));
        }
        s
    }

    pub fn reset(&self) {
        self.times.borrow_mut().clear();
    }
}

impl<B: Backend> Backend for Profiled<B> {
    type Buffer = B::Buffer;
    type Chunk = B::Chunk;

    fn kind(&self) -> BackendKind {
        self.inner.kind()
    }
    fn describe(&self) -> String {
        format!("{} [profiled]", self.inner.describe())
    }
    fn profile(&self) -> Option<&'static DeviceProfile> {
        self.inner.profile()
    }
    fn native_ops(&self) -> Vec<Op> {
        self.inner.native_ops()
    }
    fn alloc(&self, len: usize) -> Result<B::Buffer> {
        self.inner.alloc(len)
    }
    fn upload(&self, data: &[f32]) -> Result<B::Buffer> {
        self.inner.upload(data)
    }
    fn download(&self, buf: &B::Buffer, out: &mut [f32]) -> Result<()> {
        self.inner.download(buf, out)
    }
    fn len(&self, buf: &B::Buffer) -> usize {
        self.inner.len(buf)
    }
    fn upload_bytes(&self, data: &[u8]) -> Result<B::Buffer> {
        self.inner.upload_bytes(data)
    }
    fn alloc_host(&self, len: usize) -> Result<B::Buffer> {
        self.inner.alloc_host(len)
    }
    fn reserve_host(&self, bytes: usize) -> usize {
        self.inner.reserve_host(bytes)
    }
    fn reserve_scratch(&self, bytes: usize) {
        self.inner.reserve_scratch(bytes)
    }
    fn hand_over_scratch(&self) -> Result<Option<i32>> {
        self.inner.hand_over_scratch()
    }
    fn take_over_scratch(&self, token: i32) {
        self.inner.take_over_scratch(token)
    }
    fn scratch_growth(&self) -> (u64, u64) {
        self.inner.scratch_growth()
    }
    fn reserve_buffers(&self, bytes: usize) {
        self.inner.reserve_buffers(bytes)
    }
    fn host_fits(&self, lens: &[usize]) -> bool {
        self.inner.host_fits(lens)
    }
    fn vm_chunk_len(&self) -> usize {
        self.inner.vm_chunk_len()
    }
    fn alloc_virtual(&self, len: usize) -> Result<B::Buffer> {
        self.inner.alloc_virtual(len)
    }
    fn alloc_chunk(&self) -> Result<B::Chunk> {
        self.inner.alloc_chunk()
    }
    fn map_chunk(&self, buf: &mut B::Buffer, index: usize, chunk: &B::Chunk) -> Result<()> {
        self.inner.map_chunk(buf, index, chunk)
    }
    fn unmap_chunk(&self, buf: &mut B::Buffer, index: usize) -> Result<()> {
        self.inner.unmap_chunk(buf, index)
    }
    fn mem_info(&self) -> Option<(usize, usize)> {
        self.inner.mem_info()
    }
    fn device_in_use(&self) -> Option<usize> {
        self.inner.device_in_use()
    }
    fn device_allocs(&self) -> Option<(usize, usize, usize)> {
        self.inner.device_allocs()
    }
    fn host_pinned(&self) -> Option<velox_core::backend::HostPinned> {
        self.inner.host_pinned()
    }
    fn upload_bytes_host(&self, data: &[u8]) -> Result<B::Buffer> {
        self.inner.upload_bytes_host(data)
    }
    fn window_fill(&self, slot: usize, srcs: &[&B::Buffer], dsts: &mut [B::Buffer]) -> Result<()> {
        self.time("window_fill", || self.inner.window_fill(slot, srcs, dsts))
    }
    fn window_wait(&self, slot: usize) -> Result<()> {
        self.inner.window_wait(slot)
    }
    fn window_done(&self, slot: usize) -> Result<()> {
        self.inner.window_done(slot)
    }
    fn copy_batch(
        &self,
        dsts: &mut [&mut B::Buffer],
        ops: &[velox_core::CopySpec<'_, B::Buffer>],
    ) -> Result<()> {
        self.time("copy_batch", || self.inner.copy_batch(dsts, ops))
    }
    fn conv1d_silu_sessions(
        &self,
        x: &B::Buffer,
        weight: &B::Buffer,
        windows: &[velox_core::SessionWindow<'_, B::Buffer>],
        scratch: &mut B::Buffer,
        out: &mut B::Buffer,
        shape: ConvShape,
    ) -> Result<()> {
        self.time("conv1d_silu_sessions", || {
            self.inner
                .conv1d_silu_sessions(x, weight, windows, scratch, out, shape)
        })
    }
    fn gated_delta_net_sessions(
        &self,
        qkv: &B::Buffer,
        ab: &B::Buffer,
        a_log: &B::Buffer,
        dt_bias: &B::Buffer,
        windows: &[velox_core::SessionWindow<'_, B::Buffer>],
        scratch: &mut B::Buffer,
        out: &mut B::Buffer,
        shape: GdnShape,
    ) -> Result<()> {
        self.time("gated_delta_net_sessions", || {
            self.inner
                .gated_delta_net_sessions(qkv, ab, a_log, dt_bias, windows, scratch, out, shape)
        })
    }
    fn copy_batch_fixed(
        &self,
        dsts: &mut [&mut B::Buffer],
        ops: &[velox_core::CopySpec<'_, B::Buffer>],
    ) -> Result<()> {
        self.time("copy_batch_fixed", || self.inner.copy_batch_fixed(dsts, ops))
    }
    fn fused_verify_rows(&self) -> usize {
        self.inner.fused_verify_rows()
    }
    fn graph_branches(&self, n: usize, f: &mut dyn FnMut(usize) -> Result<()>) -> Result<()> {
        self.inner.graph_branches(n, f)
    }
    unsafe fn alias(&self, buf: &B::Buffer, offset: usize, len: usize) -> Option<B::Buffer> {
        // SAFETY: the caller's contract is the inner backend's.
        unsafe { self.inner.alias(buf, offset, len) }
    }
    fn host_bytes<'a>(&self, buf: &'a B::Buffer) -> Option<&'a [u8]> {
        self.inner.host_bytes(buf)
    }
    fn host_bytes_mut<'a>(&self, buf: &'a mut B::Buffer) -> Option<&'a mut [u8]> {
        self.inner.host_bytes_mut(buf)
    }
    fn synchronize(&self) -> Result<()> {
        self.inner.synchronize()
    }
    fn fence(&self) -> Result<Option<velox_core::backend::Fence>> {
        self.inner.fence()
    }
    fn bind_thread(&self) -> Result<()> {
        self.inner.bind_thread()
    }
    fn matmul(
        &self,
        x: &B::Buffer,
        w: &B::Buffer,
        y: &mut B::Buffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.time("matmul", || self.inner.matmul(x, w, y, m, n, k))
    }
    fn linear(
        &self,
        x: &B::Buffer,
        w: &WeightView<'_, B::Buffer>,
        y: &mut B::Buffer,
        m: usize,
    ) -> Result<()> {
        let name = format!(
            "linear {} {}",
            w.format.name(),
            if m == 1 { "m=1" } else { "m>1" }
        );
        self.time(&name, || self.inner.linear(x, w, y, m))
    }
    fn linear_act(&self, w: &WeightView<'_, B::Buffer>, m: usize) -> ActQuant {
        self.inner.linear_act(w, m)
    }
    fn linears(
        &self,
        x: &B::Buffer,
        xb: Option<&B::Buffer>,
        xq: Option<(&B::Buffer, u32)>,
        dsts: &mut [LinearDst<'_, '_, '_, B::Buffer>],
        scratch: &mut B::Buffer,
        m: usize,
    ) -> Result<()> {
        self.time("linears", || {
            self.inner.linears(x, xb, xq, dsts, scratch, m)
        })
    }
    fn bf16_twins(&self) -> bool {
        self.inner.bf16_twins()
    }
    fn add_rms_norm_twin(
        &self,
        acc: &mut B::Buffer,
        x: &B::Buffer,
        weight: &B::Buffer,
        y: &mut B::Buffer,
        yb: &mut B::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        self.time("add_rms_norm", || {
            self.inner
                .add_rms_norm_twin(acc, x, weight, y, yb, rows, dim, eps, kind)
        })
    }
    fn rms_norm_gated_twin(
        &self,
        x: &B::Buffer,
        weight: &B::Buffer,
        gate: &mut B::Buffer,
        gb: &mut B::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        self.time("rms_norm_gated", || {
            self.inner
                .rms_norm_gated_twin(x, weight, gate, gb, rows, dim, eps, kind)
        })
    }
    fn sigmoid_mul_twin(
        &self,
        x: &mut B::Buffer,
        gate: &B::Buffer,
        xb: &mut B::Buffer,
        len: usize,
    ) -> Result<()> {
        self.time("sigmoid_mul", || {
            self.inner.sigmoid_mul_twin(x, gate, xb, len)
        })
    }
    fn int8_twin_layout(&self, w: &WeightView<'_, B::Buffer>, m: usize) -> Option<u32> {
        self.inner.int8_twin_layout(w, m)
    }
    fn int8_twin_slots(&self, m: usize, k: usize, layout: u32) -> usize {
        self.inner.int8_twin_slots(m, k, layout)
    }
    fn add_rms_norm_q8(
        &self,
        acc: &mut B::Buffer,
        x: &B::Buffer,
        weight: &B::Buffer,
        y: &mut B::Buffer,
        yq: &mut B::Buffer,
        layout: u32,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        self.time("add_rms_norm", || {
            self.inner
                .add_rms_norm_q8(acc, x, weight, y, yq, layout, rows, dim, eps, kind)
        })
    }
    fn linear_q8(
        &self,
        xq: &B::Buffer,
        layout: u32,
        w: &WeightView<'_, B::Buffer>,
        y: &mut B::Buffer,
        m: usize,
    ) -> Result<()> {
        let name = format!("linear {} q8 twin", w.format.name());
        self.time(&name, || self.inner.linear_q8(xq, layout, w, y, m))
    }
    fn linear_swiglu_q8(
        &self,
        xq: &B::Buffer,
        layout: u32,
        gate: &WeightView<'_, B::Buffer>,
        up: &WeightView<'_, B::Buffer>,
        out: &mut B::Buffer,
        m: usize,
    ) -> Result<()> {
        let name = format!("linear_swiglu {} q8 twin", gate.format.name());
        self.time(&name, || {
            self.inner.linear_swiglu_q8(xq, layout, gate, up, out, m)
        })
    }
    fn takes_bf16(&self, w: &WeightView<'_, B::Buffer>, m: usize) -> bool {
        self.inner.takes_bf16(w, m)
    }
    fn linear_bf16(
        &self,
        xb: &B::Buffer,
        w: &WeightView<'_, B::Buffer>,
        y: &mut B::Buffer,
        m: usize,
    ) -> Result<()> {
        let name = format!("linear {} bf16 in", w.format.name());
        self.time(&name, || self.inner.linear_bf16(xb, w, y, m))
    }
    fn swiglu_twin(
        &self,
        gate: &WeightView<'_, B::Buffer>,
        up: &WeightView<'_, B::Buffer>,
        m: usize,
    ) -> bool {
        self.inner.swiglu_twin(gate, up, m)
    }
    fn linear_swiglu_twin(
        &self,
        xb: &B::Buffer,
        gate: &WeightView<'_, B::Buffer>,
        up: &WeightView<'_, B::Buffer>,
        out: &mut B::Buffer,
        outb: &mut B::Buffer,
        m: usize,
    ) -> Result<()> {
        let name = format!("linear_swiglu {} twin", gate.format.name());
        self.time(&name, || {
            self.inner.linear_swiglu_twin(xb, gate, up, out, outb, m)
        })
    }
    fn linear_swiglu(
        &self,
        x: &B::Buffer,
        gate: &WeightView<'_, B::Buffer>,
        up: &WeightView<'_, B::Buffer>,
        out: &mut B::Buffer,
        m: usize,
        scratch: &mut B::Buffer,
    ) -> Result<()> {
        let name = format!(
            "linear_swiglu {} {}",
            gate.format.name(),
            if m == 1 { "m=1" } else { "m>1" }
        );
        self.time(&name, || {
            self.inner.linear_swiglu(x, gate, up, out, m, scratch)
        })
    }
    fn linear_swiglu_act(
        &self,
        gate: &WeightView<'_, B::Buffer>,
        up: &WeightView<'_, B::Buffer>,
        m: usize,
    ) -> ActQuant {
        self.inner.linear_swiglu_act(gate, up, m)
    }
    fn fuses_swiglu(
        &self,
        gate: &WeightView<'_, B::Buffer>,
        up: &WeightView<'_, B::Buffer>,
        m: usize,
    ) -> bool {
        self.inner.fuses_swiglu(gate, up, m)
    }
    #[allow(clippy::too_many_arguments)]
    fn swiglu_down(
        &self,
        x: &B::Buffer,
        gate: &WeightView<'_, B::Buffer>,
        up: &WeightView<'_, B::Buffer>,
        down: &WeightView<'_, B::Buffer>,
        mid: &mut B::Buffer,
        y: &mut B::Buffer,
        m: usize,
        scratch: &mut B::Buffer,
    ) -> Result<()> {
        let name = if m > 1 { "swiglu_down m>1" } else { "swiglu_down m=1" };
        self.time(name, || self.inner.swiglu_down(x, gate, up, down, mid, y, m, scratch))
    }
    fn embed(
        &self,
        ids: &[u32],
        table: &WeightView<'_, B::Buffer>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        self.time("embed", || self.inner.embed(ids, table, out))
    }
    fn embed_ahead(&self, ids: &[u32], table: &WeightView<'_, B::Buffer>) -> Result<()> {
        self.inner.embed_ahead(ids, table)
    }
    fn embed_from(
        &self,
        ids: &B::Buffer,
        offset: usize,
        count: usize,
        table: &WeightView<'_, B::Buffer>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        self.time("embed_from", || {
            self.inner.embed_from(ids, offset, count, table, out)
        })
    }
    fn argmax_to(
        &self,
        x: &B::Buffer,
        limit: usize,
        dst: &mut B::Buffer,
        dst_offset: usize,
    ) -> Result<()> {
        self.time("argmax_to", || {
            self.inner.argmax_to(x, limit, dst, dst_offset)
        })
    }
    fn argmax_rows_to(
        &self,
        x: &B::Buffer,
        rows: usize,
        row_len: usize,
        limit: usize,
        dst: &mut B::Buffer,
        dst_offset: usize,
    ) -> Result<()> {
        self.time("argmax_rows_to", || {
            self.inner
                .argmax_rows_to(x, rows, row_len, limit, dst, dst_offset)
        })
    }
    fn sample_to(
        &self,
        x: &B::Buffer,
        limit: usize,
        k: usize,
        temperature: f32,
        seed: u64,
        counter: u64,
        dst: &mut B::Buffer,
        dst_offset: usize,
    ) -> Result<()> {
        self.time("sample_to", || {
            self.inner
                .sample_to(x, limit, k, temperature, seed, counter, dst, dst_offset)
        })
    }
    fn repetition_penalty_ids(
        &self,
        x: &mut B::Buffer,
        len: usize,
        ids: &B::Buffer,
        offset: usize,
        count: usize,
        penalty: f32,
    ) -> Result<()> {
        self.time("repetition_penalty_ids", || {
            self.inner
                .repetition_penalty_ids(x, len, ids, offset, count, penalty)
        })
    }
    fn fetch_u32_begin(&self, src: &B::Buffer, offset: usize, slot: usize) -> Result<()> {
        self.inner.fetch_u32_begin(src, offset, slot)
    }
    fn fetch_u32(&self, src: &B::Buffer, offset: usize, slot: usize) -> Result<u32> {
        self.inner.fetch_u32(src, offset, slot)
    }
    fn rms_norm(
        &self,
        x: &B::Buffer,
        w: &B::Buffer,
        y: &mut B::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        self.time("rms_norm", || {
            self.inner.rms_norm(x, w, y, rows, dim, eps, kind)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn add_rms_norm(
        &self,
        acc: &mut B::Buffer,
        x: &B::Buffer,
        w: &B::Buffer,
        y: &mut B::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        self.time("add_rms_norm", || {
            self.inner.add_rms_norm(acc, x, w, y, rows, dim, eps, kind)
        })
    }
    fn rms_norm_gated(
        &self,
        x: &B::Buffer,
        w: &B::Buffer,
        gate: &mut B::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        self.time("rms_norm_gated", || {
            self.inner.rms_norm_gated(x, w, gate, rows, dim, eps, kind)
        })
    }
    fn rope(&self, x: &mut B::Buffer, s: RopeShape) -> Result<()> {
        self.time("rope", || self.inner.rope(x, s))
    }
    fn silu_mul(&self, g: &mut B::Buffer, u: &B::Buffer, len: usize) -> Result<()> {
        self.time("silu_mul", || self.inner.silu_mul(g, u, len))
    }
    fn sigmoid_mul(&self, x: &mut B::Buffer, g: &B::Buffer, len: usize) -> Result<()> {
        self.time("sigmoid_mul", || self.inner.sigmoid_mul(x, g, len))
    }
    fn add(&self, acc: &mut B::Buffer, x: &B::Buffer, len: usize) -> Result<()> {
        self.time("add", || self.inner.add(acc, x, len))
    }
    fn copy(
        &self,
        src: &B::Buffer,
        so: usize,
        dst: &mut B::Buffer,
        d: usize,
        len: usize,
    ) -> Result<()> {
        self.time("copy", || self.inner.copy(src, so, dst, d, len))
    }
    fn copy_within(&self, buf: &mut B::Buffer, so: usize, d: usize, len: usize) -> Result<()> {
        self.time("copy_within", || self.inner.copy_within(buf, so, d, len))
    }
    fn attention(
        &self,
        q: &B::Buffer,
        k: &B::Buffer,
        v: &B::Buffer,
        out: &mut B::Buffer,
        s: AttnShape,
    ) -> Result<()> {
        let name = if s.tokens == 1 {
            "attention decode"
        } else {
            "attention prefill"
        };
        self.time(name, || self.inner.attention(q, k, v, out, s))
    }
    fn kv_store(
        &self,
        k: &B::Buffer,
        v: &B::Buffer,
        kc: &mut B::Buffer,
        vc: &mut B::Buffer,
        s: KvStoreShape,
    ) -> Result<()> {
        self.time("kv_store", || self.inner.kv_store(k, v, kc, vc, s))
    }
    fn kv_load(
        &self,
        kc: &B::Buffer,
        vc: &B::Buffer,
        k: &mut B::Buffer,
        v: &mut B::Buffer,
        s: KvStoreShape,
    ) -> Result<()> {
        self.time("kv_load", || self.inner.kv_load(kc, vc, k, v, s))
    }
    fn attention_cached_direct(&self, s: AttnShape) -> bool {
        self.inner.attention_cached_direct(s)
    }
    #[allow(clippy::too_many_arguments)]
    fn attention_cached(
        &self,
        q: &B::Buffer,
        kc: &B::Buffer,
        vc: &B::Buffer,
        kf: &mut B::Buffer,
        vf: &mut B::Buffer,
        out: &mut B::Buffer,
        s: AttnShape,
    ) -> Result<()> {
        self.time("attention_cached", || self.inner.attention_cached(q, kc, vc, kf, vf, out, s))
    }
    fn state_pack(
        &self,
        src: &B::Buffer,
        dst: &mut B::Buffer,
        n: usize,
        fmt: StateFormat,
    ) -> Result<()> {
        self.time("state_pack", || self.inner.state_pack(src, dst, n, fmt))
    }
    fn state_unpack(
        &self,
        src: &B::Buffer,
        dst: &mut B::Buffer,
        n: usize,
        fmt: StateFormat,
    ) -> Result<()> {
        self.time("state_unpack", || self.inner.state_unpack(src, dst, n, fmt))
    }
    fn attention_precision(&self, s: AttnShape) -> velox_core::AttnPrecision {
        self.inner.attention_precision(s)
    }
    fn attention_sparse_precision(&self, s: &AttnShape) -> velox_core::AttnPrecision {
        self.inner.attention_sparse_precision(s)
    }
    fn attention_replays(&self, s: AttnShape) -> bool {
        self.inner.attention_replays(s)
    }
    fn attention_windows_precision(&self, s: AttnShape) -> velox_core::AttnPrecision {
        self.inner.attention_windows_precision(s)
    }
    fn attention_full_precision(&self, s: FullAttnShape) -> velox_core::AttnPrecision {
        self.inner.attention_full_precision(s)
    }
    fn attention_pool(
        &self,
        q: &B::Buffer,
        k: &B::Buffer,
        v: &B::Buffer,
        out: &mut B::Buffer,
        s: FullAttnShape,
        seqs: usize,
    ) -> Result<()> {
        self.time("attention_pool", || {
            self.inner.attention_pool(q, k, v, out, s, seqs)
        })
    }
    fn probe_pool(
        &self,
        u: &B::Buffer,
        x: &B::Buffer,
        out: &mut B::Buffer,
        s: velox_core::backend::ProbePoolShape,
        seqs: usize,
    ) -> Result<()> {
        self.time("probe_pool", || self.inner.probe_pool(u, x, out, s, seqs))
    }
    fn lookup_u8(&self, src: &B::Buffer, lut: &B::Buffer, dst: &mut B::Buffer, len: usize) -> Result<()> {
        self.time("lookup_u8", || self.inner.lookup_u8(src, lut, dst, len))
    }
    fn vit_scratch(&self, s: velox_core::VitShape) -> Vec<usize> {
        self.inner.vit_scratch(s)
    }
    fn vit_layers(
        &self,
        x: &mut B::Buffer,
        layers: &[velox_core::VitLayer<'_, B::Buffer>],
        s: velox_core::VitShape,
        scratch: &mut [B::Buffer],
    ) -> Result<()> {
        self.time("vit_layers", || self.inner.vit_layers(x, layers, s, scratch))
    }
    fn vit_layers_rope(
        &self,
        x: &mut B::Buffer,
        layers: &[velox_core::VitLayer<'_, B::Buffer>],
        s: velox_core::VitShape,
        rope: velox_core::VitRope<'_, B::Buffer>,
        scratch: &mut [B::Buffer],
    ) -> Result<()> {
        self.time("vit_layers_rope", || self.inner.vit_layers_rope(x, layers, s, rope, scratch))
    }
    fn attention_full_seqs(
        &self,
        q: &B::Buffer,
        k: &B::Buffer,
        v: &B::Buffer,
        out: &mut B::Buffer,
        s: FullAttnShape,
        seqs: usize,
    ) -> Result<()> {
        self.time("attention_full", || {
            self.inner.attention_full_seqs(q, k, v, out, s, seqs)
        })
    }
    fn conv1d_silu(
        &self,
        x: &B::Buffer,
        w: &B::Buffer,
        st: &mut B::Buffer,
        out: &mut B::Buffer,
        s: ConvShape,
    ) -> Result<()> {
        self.time("conv1d_silu", || self.inner.conv1d_silu(x, w, st, out, s))
    }
    fn gated_delta_net(
        &self,
        qkv: &B::Buffer,
        ab: &B::Buffer,
        a_log: &B::Buffer,
        dt: &B::Buffer,
        st: &mut B::Buffer,
        out: &mut B::Buffer,
        s: GdnShape,
    ) -> Result<()> {
        let name = if s.tokens == 1 {
            "gated_delta_net decode"
        } else {
            "gated_delta_net prefill"
        };
        self.time(name, || {
            self.inner.gated_delta_net(qkv, ab, a_log, dt, st, out, s)
        })
    }
    fn gdn_replay(
        &self,
        layers: &mut [velox_core::GdnReplayLayer<'_, B::Buffer>],
        conv: ConvShape,
        gdn: GdnShape,
    ) -> Result<()> {
        self.time("gdn_replay", || self.inner.gdn_replay(layers, conv, gdn))
    }
    fn attention_full(
        &self,
        q: &B::Buffer,
        k: &B::Buffer,
        v: &B::Buffer,
        out: &mut B::Buffer,
        s: FullAttnShape,
    ) -> Result<()> {
        self.time("attention_full (vision)", || {
            self.inner.attention_full(q, k, v, out, s)
        })
    }
    fn layer_norm(
        &self,
        x: &B::Buffer,
        w: &B::Buffer,
        b: &B::Buffer,
        y: &mut B::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.time("layer_norm", || {
            self.inner.layer_norm(x, w, b, y, rows, dim, eps)
        })
    }
    fn add_bias(&self, x: &mut B::Buffer, bias: &B::Buffer, rows: usize, dim: usize) -> Result<()> {
        self.time("add_bias", || self.inner.add_bias(x, bias, rows, dim))
    }

    fn snake_beta(
        &self,
        x: &mut B::Buffer,
        alpha: &B::Buffer,
        inv_beta: &B::Buffer,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        self.time("snake_beta", || {
            self.inner.snake_beta(x, alpha, inv_beta, rows, dim)
        })
    }
    fn resize_patchify(
        &self,
        src: &B::Buffer,
        plan: &velox_core::backend::ResizePlan,
        tmp: &mut B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        self.time("resize_patchify", || self.inner.resize_patchify(src, plan, tmp, out))
    }
    fn gelu(&self, x: &mut B::Buffer, len: usize, kind: GeluKind) -> Result<()> {
        self.time("gelu", || self.inner.gelu(x, len, kind))
    }
    fn split_cols(
        &self,
        src: &B::Buffer,
        rows: usize,
        src_cols: usize,
        outs: &mut [(&mut B::Buffer, usize, usize)],
    ) -> Result<()> {
        self.time("split_cols", || {
            self.inner.split_cols(src, rows, src_cols, outs)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn swiglu(
        &self,
        src: &B::Buffer,
        rows: usize,
        src_cols: usize,
        gate: usize,
        up: usize,
        width: usize,
        out: &mut B::Buffer,
    ) -> Result<()> {
        self.time("swiglu", || {
            self.inner.swiglu(src, rows, src_cols, gate, up, width, out)
        })
    }
    fn concat_cols(
        &self,
        a: &B::Buffer,
        b: &B::Buffer,
        out: &mut B::Buffer,
        rows: usize,
        a_cols: usize,
        b_cols: usize,
    ) -> Result<()> {
        self.time("concat_cols", || {
            self.inner.concat_cols(a, b, out, rows, a_cols, b_cols)
        })
    }
    fn top_k(
        &self,
        x: &B::Buffer,
        rows: usize,
        row_len: usize,
        limit: usize,
        k: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        self.time("top_k", || self.inner.top_k(x, rows, row_len, limit, k))
    }
    fn log_softmax_gather(
        &self,
        x: &B::Buffer,
        rows: usize,
        row_len: usize,
        limit: usize,
        ids: &[u32],
    ) -> Result<Vec<f32>> {
        self.time("log_softmax_gather", || {
            self.inner.log_softmax_gather(x, rows, row_len, limit, ids)
        })
    }
    fn conv1d_silu_windows(
        &self,
        x: &B::Buffer,
        w: &B::Buffer,
        si: &B::Buffer,
        out: &mut B::Buffer,
        s: ConvShape,
        windows: usize,
    ) -> Result<()> {
        self.time("conv1d_silu_windows", || {
            self.inner.conv1d_silu_windows(x, w, si, out, s, windows)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net_windows(
        &self,
        qkv: &B::Buffer,
        ab: &B::Buffer,
        a_log: &B::Buffer,
        dt_bias: &B::Buffer,
        si: &B::Buffer,
        out: &mut B::Buffer,
        s: GdnShape,
        windows: usize,
    ) -> Result<()> {
        self.time("gated_delta_net_windows", || {
            self.inner
                .gated_delta_net_windows(qkv, ab, a_log, dt_bias, si, out, s, windows)
        })
    }
    fn attention_windows(
        &self,
        q: &B::Buffer,
        k: &B::Buffer,
        v: &B::Buffer,
        out: &mut B::Buffer,
        s: AttnShape,
        window: usize,
    ) -> Result<()> {
        self.time("attention_windows", || {
            self.inner.attention_windows(q, k, v, out, s, window)
        })
    }
    fn rope_positions(&self, x: &mut B::Buffer, p: &[u32], s: RopePosShape) -> Result<()> {
        self.time("rope_positions", || self.inner.rope_positions(x, p, s))
    }
    fn rope_table(&self, p: &[u32], s: RopePosShape) -> Result<B::Buffer> {
        self.time("rope_table", || self.inner.rope_table(p, s))
    }
    fn add_bias_rope(
        &self,
        x: &mut B::Buffer,
        bias: Option<&B::Buffer>,
        p: &[u32],
        table: &B::Buffer,
        s: RopePosShape,
    ) -> Result<()> {
        self.time("add_bias_rope", || {
            self.inner.add_bias_rope(x, bias, p, table, s)
        })
    }
    fn transpose_heads(
        &self,
        x: &B::Buffer,
        y: &mut B::Buffer,
        rows: usize,
        a: usize,
        b: usize,
        dim: usize,
    ) -> Result<()> {
        self.time("transpose_heads", || {
            self.inner.transpose_heads(x, y, rows, a, b, dim)
        })
    }
    fn kv_scatter(
        &self,
        k: &B::Buffer,
        v: &B::Buffer,
        kp: &mut B::Buffer,
        vp: &mut B::Buffer,
        dst: &[u32],
        s: velox_core::PoolShape,
    ) -> Result<()> {
        self.time("kv_scatter", || self.inner.kv_scatter(k, v, kp, vp, dst, s))
    }
    fn rope_cos_sin(
        &self,
        positions: &[u32],
        head_dim: usize,
        theta: f32,
        table: &mut B::Buffer,
    ) -> Result<()> {
        self.time("rope_cos_sin", || {
            self.inner.rope_cos_sin(positions, head_dim, theta, table)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope_kv(
        &self,
        qkv: &B::Buffer,
        qn: &B::Buffer,
        kn: &B::Buffer,
        table: &B::Buffer,
        q_out: &mut B::Buffer,
        kp: &mut B::Buffer,
        vp: &mut B::Buffer,
        dst: &[u32],
        s: velox_core::QkvRopeShape,
    ) -> Result<()> {
        self.time("qk_norm_rope_kv", || {
            self.inner
                .qk_norm_rope_kv(qkv, qn, kn, table, q_out, kp, vp, dst, s)
        })
    }
    fn attention_ranges(
        &self,
        q: &B::Buffer,
        kp: &B::Buffer,
        vp: &B::Buffer,
        out: &mut B::Buffer,
        ranges: &[(u32, u32)],
        s: velox_core::PoolShape,
    ) -> Result<()> {
        self.time("attention_ranges", || {
            self.inner.attention_ranges(q, kp, vp, out, ranges, s)
        })
    }
    fn attention_causal_seqs(
        &self,
        q: &B::Buffer,
        k: &B::Buffer,
        v: &B::Buffer,
        out: &mut B::Buffer,
        starts: &[u32],
        s: velox_core::backend::SeqsAttnShape,
    ) -> Result<()> {
        self.time("attention_causal_seqs", || {
            self.inner.attention_causal_seqs(q, k, v, out, starts, s)
        })
    }
    fn attention_prefix_seqs(
        &self,
        q: &B::Buffer,
        k: &B::Buffer,
        v: &B::Buffer,
        out: &mut B::Buffer,
        seqs: &[velox_core::backend::PrefixSeq],
        s: velox_core::backend::SeqsAttnShape,
    ) -> Result<()> {
        self.time("attention_prefix_seqs", || {
            self.inner.attention_prefix_seqs(q, k, v, out, seqs, s)
        })
    }
    fn conv2d(
        &self,
        x: &B::Buffer,
        weight: &B::Buffer,
        bias: Option<&B::Buffer>,
        y: &mut B::Buffer,
        s: velox_core::Conv2dShape,
    ) -> Result<()> {
        self.time("conv2d", || self.inner.conv2d(x, weight, bias, y, s))
    }
    fn conv2d_f16(
        &self,
        x: &B::Buffer,
        weight: &B::Buffer,
        bias: Option<&B::Buffer>,
        y: &mut B::Buffer,
        s: velox_core::Conv2dShape,
    ) -> Result<()> {
        self.time("conv2d_f16", || self.inner.conv2d_f16(x, weight, bias, y, s))
    }
    fn max_pool2d(
        &self,
        x: &B::Buffer,
        y: &mut B::Buffer,
        s: velox_core::Conv2dShape,
    ) -> Result<()> {
        self.time("max_pool2d", || self.inner.max_pool2d(x, y, s))
    }
    fn upsample_bilinear(
        &self,
        x: &B::Buffer,
        y: &mut B::Buffer,
        s: velox_core::UpsampleShape,
    ) -> Result<()> {
        self.time("upsample_bilinear", || {
            self.inner.upsample_bilinear(x, y, s)
        })
    }
    fn deform_sample(
        &self,
        x: &B::Buffer,
        offsets: &B::Buffer,
        y: &mut B::Buffer,
        s: velox_core::DeformShape,
    ) -> Result<()> {
        self.time("deform_sample", || {
            self.inner.deform_sample(x, offsets, y, s)
        })
    }
    fn activate(
        &self,
        x: &B::Buffer,
        y: &mut B::Buffer,
        f: velox_core::Activation,
        n: usize,
    ) -> Result<()> {
        self.time("activate", || self.inner.activate(x, y, f, n))
    }
    fn im2col_3x3s2(
        &self,
        x: &B::Buffer,
        y: &mut B::Buffer,
        s: velox_core::Im2colShape,
    ) -> Result<()> {
        self.time("im2col_3x3s2", || self.inner.im2col_3x3s2(x, y, s))
    }
    fn add_bias_gelu(
        &self,
        x: &mut B::Buffer,
        bias: &B::Buffer,
        rows: usize,
        dim: usize,
        kind: GeluKind,
    ) -> Result<()> {
        self.time("add_bias_gelu", || {
            self.inner.add_bias_gelu(x, bias, rows, dim, kind)
        })
    }
    fn add_bias_add_layer_norm(
        &self,
        acc: &mut B::Buffer,
        x: &mut B::Buffer,
        bias: &B::Buffer,
        weight: &B::Buffer,
        norm_bias: &B::Buffer,
        y: &mut B::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.time("add_bias_add_layer_norm", || {
            self.inner
                .add_bias_add_layer_norm(acc, x, bias, weight, norm_bias, y, rows, dim, eps)
        })
    }
    fn copy2d(&self, src: &B::Buffer, dst: &mut B::Buffer, s: Copy2dShape) -> Result<()> {
        self.time("copy2d", || self.inner.copy2d(src, dst, s))
    }
    fn dyn_conv(
        &self,
        x: &B::Buffer,
        base: &B::Buffer,
        delta: &B::Buffer,
        out: &mut B::Buffer,
        s: DynConvShape,
    ) -> Result<()> {
        self.time("dyn_conv", || self.inner.dyn_conv(x, base, delta, out, s))
    }
    #[allow(clippy::too_many_arguments)]
    fn attention_block(
        &self,
        q: &B::Buffer,
        k_ctx: &B::Buffer,
        v_ctx: &B::Buffer,
        k_blk: &B::Buffer,
        v_blk: &B::Buffer,
        out: &mut B::Buffer,
        s: BlockAttnShape,
    ) -> Result<()> {
        self.time("attention_block", || {
            self.inner
                .attention_block(q, k_ctx, v_ctx, k_blk, v_blk, out, s)
        })
    }
    fn write_at(&self, dst: &mut B::Buffer, offset: usize, data: &[f32]) -> Result<()> {
        self.time("write_at", || self.inner.write_at(dst, offset, data))
    }
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_groups(
        &self,
        x: &B::Buffer,
        weight: &B::Buffer,
        y: &mut B::Buffer,
        rows: usize,
        groups: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.time("rms_norm_groups", || {
            self.inner
                .rms_norm_groups(x, weight, y, rows, groups, dim, eps)
        })
    }
    fn silu(&self, x: &mut B::Buffer, len: usize) -> Result<()> {
        self.time("silu", || self.inner.silu(x, len))
    }
    fn hc_mix(
        &self,
        xn: &B::Buffer,
        gate: &B::Buffer,
        out: &mut B::Buffer,
        rows: usize,
        streams: usize,
        dim: usize,
    ) -> Result<()> {
        self.time("hc_mix", || {
            self.inner.hc_mix(xn, gate, out, rows, streams, dim)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn hc_lo(
        &self,
        r: &mut B::Buffer,
        norm: &B::Buffer,
        down: &WeightView<'_, B::Buffer>,
        inject: Option<(&WeightView<'_, B::Buffer>, &mut B::Buffer)>,
        combine: Option<velox_core::HcCombineIn<'_, B::Buffer>>,
        xn: &mut B::Buffer,
        lo: &mut B::Buffer,
        s: HcPreShape,
    ) -> Result<()> {
        self.time("hc_lo", || {
            self.inner.hc_lo(r, norm, down, inject, combine, xn, lo, s)
        })
    }
    fn hc_mix_up(
        &self,
        xn: &B::Buffer,
        lo: &B::Buffer,
        up: &WeightView<'_, B::Buffer>,
        gate: &mut B::Buffer,
        h: &mut B::Buffer,
        s: HcPreShape,
    ) -> Result<()> {
        self.time("hc_mix_up", || self.inner.hc_mix_up(xn, lo, up, gate, h, s))
    }
    #[allow(clippy::too_many_arguments)]
    fn conv1d_silu_gated_delta_net(
        &self,
        x: &B::Buffer,
        conv_weight: &B::Buffer,
        conv_state: &mut B::Buffer,
        conv_out: &mut B::Buffer,
        ab: &B::Buffer,
        a_log: &B::Buffer,
        dt_bias: &B::Buffer,
        state: &mut B::Buffer,
        out: &mut B::Buffer,
        conv: velox_core::ConvShape,
        gdn: velox_core::GdnShape,
    ) -> Result<()> {
        self.time("conv1d_silu_gated_delta_net", || {
            self.inner.conv1d_silu_gated_delta_net(
                x,
                conv_weight,
                conv_state,
                conv_out,
                ab,
                a_log,
                dt_bias,
                state,
                out,
                conv,
                gdn,
            )
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn hc_premix(
        &self,
        r: &mut B::Buffer,
        norm: &B::Buffer,
        down: &WeightView<'_, B::Buffer>,
        up: &WeightView<'_, B::Buffer>,
        inject: Option<(&WeightView<'_, B::Buffer>, &mut B::Buffer)>,
        combine: Option<velox_core::HcCombineIn<'_, B::Buffer>>,
        xn: &mut B::Buffer,
        lo: &mut B::Buffer,
        gate: &mut B::Buffer,
        h: &mut B::Buffer,
        s: HcPreShape,
    ) -> Result<()> {
        self.time("hc_premix", || {
            self.inner
                .hc_premix(r, norm, down, up, inject, combine, xn, lo, gate, h, s)
        })
    }
    fn serves_hc_bf16r(&self, s: &HcPreShape) -> bool {
        self.inner.serves_hc_bf16r(s)
    }
    fn f32_to_bf16(&self, src: &B::Buffer, dst: &mut B::Buffer, n: usize) -> Result<()> {
        self.time("f32_to_bf16", || self.inner.f32_to_bf16(src, dst, n))
    }
    fn bf16_to_f32(&self, src: &B::Buffer, dst: &mut B::Buffer, n: usize) -> Result<()> {
        self.time("bf16_to_f32", || self.inner.bf16_to_f32(src, dst, n))
    }
    #[allow(clippy::too_many_arguments)]
    fn hc_premix_bf16r(
        &self,
        rb: &mut B::Buffer,
        r: &mut B::Buffer,
        r_live: bool,
        norm: &B::Buffer,
        down: &WeightView<'_, B::Buffer>,
        up: &WeightView<'_, B::Buffer>,
        inject: Option<(&WeightView<'_, B::Buffer>, &mut B::Buffer)>,
        combine: Option<velox_core::HcCombineIn<'_, B::Buffer>>,
        xn: &mut B::Buffer,
        lo: &mut B::Buffer,
        gate: &mut B::Buffer,
        h: &mut B::Buffer,
        s: HcPreShape,
    ) -> Result<()> {
        self.time("hc_premix", || {
            self.inner.hc_premix_bf16r(
                rb, r, r_live, norm, down, up, inject, combine, xn, lo, gate, h, s,
            )
        })
    }
    fn hc_combine(
        &self,
        res: &mut B::Buffer,
        y: &B::Buffer,
        inject: &B::Buffer,
        s: HcCombineShape,
    ) -> Result<()> {
        self.time("hc_combine", || self.inner.hc_combine(res, y, inject, s))
    }
    #[allow(clippy::too_many_arguments)]
    fn ple_gate(
        &self,
        key_n: &B::Buffer,
        q_n: &B::Buffer,
        value: &B::Buffer,
        out: &mut B::Buffer,
        rows: usize,
        streams: usize,
        dim: usize,
    ) -> Result<()> {
        self.time("ple_gate", || {
            self.inner
                .ple_gate(key_n, q_n, value, out, rows, streams, dim)
        })
    }
    fn conv1d_dilated_silu(
        &self,
        x: &B::Buffer,
        weight: &B::Buffer,
        state: &mut B::Buffer,
        out: &mut B::Buffer,
        s: DilatedConvShape,
    ) -> Result<()> {
        self.time("conv1d_dilated_silu", || {
            self.inner.conv1d_dilated_silu(x, weight, state, out, s)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn ple_mix(
        &self,
        key_gv: &mut B::Buffer,
        r: &B::Buffer,
        value: &B::Buffer,
        norm_key: &B::Buffer,
        norm_query: &B::Buffer,
        norm_conv: &B::Buffer,
        xn: &mut B::Buffer,
        q_scratch: &mut B::Buffer,
        rows: usize,
        streams: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.time("ple_mix", || {
            self.inner.ple_mix(
                key_gv, r, value, norm_key, norm_query, norm_conv, xn, q_scratch, rows, streams, dim, eps,
            )
        })
    }
    fn conv1d_dilated_silu_add(
        &self,
        x: &B::Buffer,
        weight: &B::Buffer,
        state: &mut B::Buffer,
        r: &mut B::Buffer,
        gv: &B::Buffer,
        conv: &mut B::Buffer,
        s: DilatedConvShape,
    ) -> Result<()> {
        self.time("conv1d_dilated_silu_add", || {
            self.inner.conv1d_dilated_silu_add(x, weight, state, r, gv, conv, s)
        })
    }
    fn dspine2(&self, op: velox_core::dspine2::Dsp2Op<'_, Self::Buffer>) -> Result<()> {
        self.time("dspine2", || self.inner.dspine2(op))
    }

    fn flexglue(&self, op: velox_core::flexglue::FlexOp<'_, Self::Buffer>) -> Result<()> {
        self.time(op.name(), || self.inner.flexglue(op))
    }

    fn prev_gate(
        &self,
        packed: &Self::Buffer,
        bias: &Self::Buffer,
        out: &mut Self::Buffer,
        s: PrevGateShape,
    ) -> Result<()> {
        self.time("prev_gate", || self.inner.prev_gate(packed, bias, out, s))
    }

    fn rms_residual_add(
        &self,
        x: &mut Self::Buffer,
        delta: &Self::Buffer,
        rms: &mut Self::Buffer,
        s: RmsResidualShape,
    ) -> Result<()> {
        self.time("rms_residual_add", || {
            self.inner.rms_residual_add(x, delta, rms, s)
        })
    }

    fn sigmoid_scale_rows(
        &self,
        x: &mut B::Buffer,
        gate: &B::Buffer,
        s: RowGateShape,
    ) -> Result<()> {
        self.time("sigmoid_scale_rows", || {
            self.inner.sigmoid_scale_rows(x, gate, s)
        })
    }
    fn sigmoid_scale_rows_add(
        &self,
        x: &mut B::Buffer,
        gate: &B::Buffer,
        add: &B::Buffer,
        s: RowGateShape,
    ) -> Result<()> {
        self.time("sigmoid_scale_rows_add", || {
            self.inner.sigmoid_scale_rows_add(x, gate, add, s)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_sigmoid_gated(
        &self,
        x: &B::Buffer,
        weight: &B::Buffer,
        gate: &mut B::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        self.time("rms_norm_sigmoid_gated", || {
            self.inner
                .rms_norm_sigmoid_gated(x, weight, gate, rows, dim, eps, kind)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_sigmoid_gated_linear(
        &self,
        x: &B::Buffer,
        weight: &B::Buffer,
        gate: &mut B::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
        w: &WeightView<'_, B::Buffer>,
        y: &mut B::Buffer,
        tokens: usize,
    ) -> Result<()> {
        self.time("rms_norm_sigmoid_gated_linear", || {
            self.inner.rms_norm_sigmoid_gated_linear(
                x, weight, gate, rows, dim, eps, kind, w, y, tokens,
            )
        })
    }
    fn sigmoid_mul_linear(
        &self,
        x: &mut B::Buffer,
        gate: &B::Buffer,
        w: &WeightView<'_, B::Buffer>,
        y: &mut B::Buffer,
        tokens: usize,
    ) -> Result<()> {
        self.time("sigmoid_mul_linear", || {
            self.inner.sigmoid_mul_linear(x, gate, w, y, tokens)
        })
    }
    fn norm_rope(
        &self,
        parts: &mut [NormRopePart<'_, '_, B::Buffer>],
        s: NormRopeShape,
    ) -> Result<()> {
        self.time("norm_rope", || self.inner.norm_rope(parts, s))
    }
    fn moe_route(
        &self,
        logits: &B::Buffer,
        ids: &mut B::Buffer,
        weights: &mut B::Buffer,
        counts: Option<&mut B::Buffer>,
        s: MoeRouteShape,
    ) -> Result<()> {
        self.time("moe_route", || {
            self.inner.moe_route(logits, ids, weights, counts, s)
        })
    }
    fn moe_lendable_slots(&self, bank: &ExpertBank<'_, B::Buffer>) -> Result<usize> {
        self.inner.moe_lendable_slots(bank)
    }
    fn runs_shared_kernels(&self) -> bool {
        self.inner.runs_shared_kernels()
    }
    fn moe_uses_lent_slots(&self) -> bool {
        self.inner.moe_uses_lent_slots()
    }
    fn moe_map_written(&self, map: &B::Buffer, slots: &[i32]) {
        self.inner.moe_map_written(map, slots);
    }
    fn moe_lend_slots(&self, lend: bool) -> Result<()> {
        self.inner.moe_lend_slots(lend)
    }
    fn moe_bank_whole(&self, whole: bool) -> Result<bool> {
        self.inner.moe_bank_whole(whole)
    }
    fn moe_scratch_len(&self, bank: &ExpertBank<'_, B::Buffer>, rows: usize, k: usize) -> usize {
        self.inner.moe_scratch_len(bank, rows, k)
    }
    #[allow(clippy::too_many_arguments)]
    fn moe_experts(
        &self,
        x: &B::Buffer,
        ids: &B::Buffer,
        weights: &B::Buffer,
        bank: &ExpertBank<'_, B::Buffer>,
        y: &mut B::Buffer,
        scratch: &mut B::Buffer,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        self.time("moe_experts", || {
            self.inner
                .moe_experts(x, ids, weights, bank, y, scratch, rows, k)
        })
    }
    fn moe_experts_act(&self, bank: &ExpertBank<'_, B::Buffer>, rows: usize) -> ActQuant {
        self.inner.moe_experts_act(bank, rows)
    }
    fn serves_moe_add(
        &self,
        bank: &ExpertBank<'_, B::Buffer>,
        gate: &WeightView<'_, B::Buffer>,
        up: &WeightView<'_, B::Buffer>,
        down: &WeightView<'_, B::Buffer>,
        rows: usize,
        k: usize,
    ) -> bool {
        self.inner.serves_moe_add(bank, gate, up, down, rows, k)
    }
    fn linear_row_gate(
        &self,
        x: &B::Buffer,
        w: &WeightView<'_, B::Buffer>,
        y: &mut B::Buffer,
        m: usize,
        gate: &B::Buffer,
        s: RowGateShape,
    ) -> Result<()> {
        self.time("linear_row_gate", || {
            self.inner.linear_row_gate(x, w, y, m, gate, s)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_add(
        &self,
        x: &B::Buffer,
        ids: &B::Buffer,
        weights: &B::Buffer,
        bank: &ExpertBank<'_, B::Buffer>,
        y: &mut B::Buffer,
        routed: &mut B::Buffer,
        scratch: &mut B::Buffer,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        self.time("moe_experts_add", || {
            self.inner
                .moe_experts_add(x, ids, weights, bank, y, routed, scratch, rows, k)
        })
    }
    fn gdn_bf16(&self, tokens: usize) -> bool {
        self.inner.gdn_bf16(tokens)
    }
    fn linears_bf16(
        &self,
        x: &B::Buffer,
        dsts: &mut [LinearDst<'_, '_, '_, B::Buffer>],
        bf16: u32,
        m: usize,
    ) -> Result<()> {
        self.time("linears_bf16", || self.inner.linears_bf16(x, dsts, bf16, m))
    }
    #[allow(clippy::too_many_arguments)]
    fn conv1d_silu_gated_delta_net_bf16(
        &self,
        x16: &B::Buffer,
        conv_weight: &B::Buffer,
        conv_state: &mut B::Buffer,
        ab: &B::Buffer,
        a_log: &B::Buffer,
        dt_bias: &B::Buffer,
        state: &mut B::Buffer,
        out16: &mut B::Buffer,
        conv: ConvShape,
        gdn: GdnShape,
    ) -> Result<()> {
        self.time("conv1d_silu_gated_delta_net_bf16", || {
            self.inner.conv1d_silu_gated_delta_net_bf16(
                x16,
                conv_weight,
                conv_state,
                ab,
                a_log,
                dt_bias,
                state,
                out16,
                conv,
                gdn,
            )
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_sigmoid_gated_linear_bf16(
        &self,
        x16: &B::Buffer,
        weight: &B::Buffer,
        gate16: &B::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
        w: &WeightView<'_, B::Buffer>,
        y: &mut B::Buffer,
        tokens: usize,
    ) -> Result<()> {
        self.time("rms_norm_sigmoid_gated_linear_bf16", || {
            self.inner.rms_norm_sigmoid_gated_linear_bf16(
                x16, weight, gate16, rows, dim, eps, kind, w, y, tokens,
            )
        })
    }
    fn qsa_pool(
        &self,
        raw: Option<&B::Buffer>,
        weight: &B::Buffer,
        positions: Option<&B::Buffer>,
        pooled: &mut B::Buffer,
        s: QsaPoolShape,
    ) -> Result<()> {
        self.time("qsa_pool", || {
            self.inner.qsa_pool(raw, weight, positions, pooled, s)
        })
    }
    fn store_rows_bf16(
        &self,
        src: &B::Buffer,
        dst: &mut B::Buffer,
        s: StoreRowsShape,
    ) -> Result<()> {
        self.time("store_rows_bf16", || {
            self.inner.store_rows_bf16(src, dst, s)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn kv_gather(
        &self,
        k: &B::Buffer,
        v: &B::Buffer,
        k_far: &B::Buffer,
        v_far: &B::Buffer,
        sel: &B::Buffer,
        k_out: &mut B::Buffer,
        v_out: &mut B::Buffer,
        sel_out: &mut B::Buffer,
        s: KvGatherShape,
    ) -> Result<()> {
        self.time("kv_gather", || {
            self.inner
                .kv_gather(k, v, k_far, v_far, sel, k_out, v_out, sel_out, s)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn ple_embed(
        &self,
        table: &B::Buffer,
        lut: &B::Buffer,
        ctl: &B::Buffer,
        ids: &B::Buffer,
        ids_offset: usize,
        hist_in: &B::Buffer,
        hist_out: &mut B::Buffer,
        out: &mut B::Buffer,
        s: PleEmbedShape,
    ) -> Result<()> {
        self.time("ple_embed", || {
            self.inner
                .ple_embed(table, lut, ctl, ids, ids_offset, hist_in, hist_out, out, s)
        })
    }
    fn ple_embed_ahead(
        &self,
        table: &B::Buffer,
        lut: &B::Buffer,
        ctl: &B::Buffer,
        ids: &B::Buffer,
        ids_offset: usize,
        hist_in: &B::Buffer,
        hist_out: &mut B::Buffer,
        out: &mut B::Buffer,
        s: PleEmbedShape,
    ) -> Result<()> {
        self.time("ple_embed_ahead", || {
            self.inner
                .ple_embed_ahead(table, lut, ctl, ids, ids_offset, hist_in, hist_out, out, s)
        })
    }
    fn ple_join(&self) -> Result<()> {
        self.inner.ple_join()
    }
    fn qsa_select(
        &self,
        q: &B::Buffer,
        pooled: &B::Buffer,
        sel: &mut B::Buffer,
        scratch: &mut B::Buffer,
        s: QsaSelectShape,
    ) -> Result<()> {
        self.time("qsa_select", || {
            self.inner.qsa_select(q, pooled, sel, scratch, s)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn qsa_select_windows(
        &self,
        q: &B::Buffer,
        pooled: &B::Buffer,
        sel: &mut B::Buffer,
        scratch: &mut B::Buffer,
        s: QsaSelectShape,
        wlen: usize,
        wshift: usize,
    ) -> Result<()> {
        self.time("qsa_select_windows", || {
            self.inner.qsa_select_windows(q, pooled, sel, scratch, s, wlen, wshift)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn attention_sparse(
        &self,
        q: &B::Buffer,
        k: &B::Buffer,
        v: &B::Buffer,
        sel: &B::Buffer,
        sel_len: usize,
        out: &mut B::Buffer,
        s: AttnShape,
    ) -> Result<()> {
        self.time("attention_sparse", || {
            self.inner.attention_sparse(q, k, v, sel, sel_len, out, s)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn attention_selected(
        &self,
        q: &B::Buffer,
        k: &B::Buffer,
        v: &B::Buffer,
        sel: &B::Buffer,
        sel_len: usize,
        out: &mut B::Buffer,
        s: AttnShape,
    ) -> Result<()> {
        self.time("attention_selected", || {
            self.inner.attention_selected(q, k, v, sel, sel_len, out, s)
        })
    }
}
