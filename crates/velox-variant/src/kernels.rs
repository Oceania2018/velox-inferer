//! RTX 5090 kernel set: rtx-5090-24g's (rtx-5060-ti lineage: IQ3_XXS, int8 prefill, A16 NVFP4,
//! chunked Gated DeltaNet, MoE) with grids for 170 SMs, plus this branch's own kernels where they
//! measure faster on this card: NVFP4 A4 prefill and its fused SwiGLU, FP8 (A16 and A8), f32-cache
//! flash attention, matmul and the groupwise bf16 prefill kernel. GGML runs the rtx5060 int8
//! kernels (Int8G32 / Int8G256, as the importer's AllowA8 permits): q4_k [17408,5120] m=8 52 vs
//! 76 us, m=512 360 vs 4672 us against this branch's former bf16 kernel. File and symbol names keep
//! their origin (rtx5060 / velox_5060, rtx5090 / velox_5090) so commits from either branch apply
//! unchanged. Each override tries the tuned kernel and falls back to the portable one when the
//! kernel reports the shape as unsupported.

use velox_core::backend::{
    linear_part_whole, ActPolicy, ActQuant, AttnPrecision, AttnShape, ExpertBank, FullAttnShape,
    GeluKind, HcCombineIn, HcPreShape, KvStoreShape, LinearDst, LinearPart, MoeRouteShape,
    MoeSharedDown, NormKind, QsaPoolShape, QsaSelectShape, RowGateShape, VitLayer, VitShape,
    WeightView,
};
use velox_core::check::to_i32;
use velox_core::dspine2::Dsp2Op;
use velox_core::{Error, KvFormat, Op, Result, WeightFormat};
use velox_cuda::{graph_mode, portable, status, CudaBuffer, CudaKernels, GraphMode};

extern "C" {
    fn velox_5060_linear_a4(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        input_divisor: f32,
        y: *mut f32,
    ) -> i32;
    fn velox_5060_attention_verify_nvfp4(
        q: *const f32,
        k: *const u8,
        v: *const u8,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        pos0: i32,
        scale: f32,
        norm: f32,
        params: *const i64,
        kv_grid: i32,
    ) -> i32;
    fn velox_5060_linear_skinny16(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        format: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5060_linear_swiglu_iq3_direct(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        gate_begin: i64,
        up_w: *const u8,
        up_parent_rows: i64,
        up_begin: i64,
        k: i64,
        rows: i32,
        out: *mut f32,
    ) -> i32;
    fn velox_5060_linear_swiglu_skinny_iq3(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        gate_begin: i64,
        up_w: *const u8,
        up_parent_rows: i64,
        up_begin: i64,
        k: i64,
        rows: i32,
        out: *mut f32,
    ) -> i32;
    fn velox_5060_linear_nvfp4_sliced(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5060_linear_rs_sliced(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        format: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5060_linear_bf16_skinny(
        x: *const f32,
        m: i32,
        w: *const u8,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
        ldy: i64,
    ) -> i32;
    fn velox_5060_q8_quantize(x: *const f32, m: i32, k: i64, layout: i32) -> i32;
    fn velox_5060_q8_act_bytes(m: i32, k: i64) -> usize;
    fn velox_5060_add_rms_norm_q8(
        acc: *mut f32,
        x: *const f32,
        weight: *const f32,
        y: *mut f32,
        blob: *mut u8,
        layout: i32,
        rows: i32,
        dim: i32,
        eps: f32,
        offset: i32,
    ) -> i32;
    fn velox_5060_linear_iq3_q8_from(
        blob: *const u8,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
        ldy: i64,
    ) -> i32;
    fn velox_5060_linear_rs_q8_from(
        blob: *const u8,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        format: i32,
        y: *mut f32,
        ldy: i64,
    ) -> i32;
    fn velox_5060_linear_swiglu_iq3_q8_from(
        blob: *const u8,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        gate_begin: i64,
        up_w: *const u8,
        up_parent_rows: i64,
        up_begin: i64,
        k: i64,
        rows: i32,
        out: *mut f32,
    ) -> i32;
    fn velox_5060_bf16_act(x: *const f32, m: i32, k: i64, xb: *mut *const u8) -> i32;
    fn velox_5060_gdn_chunk(
        qkv: *const f32,
        ab: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        state_in: *const f32,
        state: *mut f32,
        out: *mut f32,
        tokens: i32,
        k_heads: i32,
        v_heads: i32,
        k_dim: i32,
        v_dim: i32,
    ) -> i32;
    fn velox_5060_gdn_chunk_conv_bf16(
        x16: *const u16,
        conv_w: *const f32,
        conv_state: *mut f32,
        ab: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        state: *mut f32,
        out16: *mut u16,
        tokens: i32,
        k_heads: i32,
        v_heads: i32,
        k_dim: i32,
        v_dim: i32,
    ) -> i32;
    fn velox_5060_gdn_chunk_conv(
        x: *const f32,
        conv_w: *const f32,
        conv_state: *mut f32,
        conv_out: *mut f32,
        ab: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        state: *mut f32,
        out: *mut f32,
        tokens: i32,
        k_heads: i32,
        v_heads: i32,
        k_dim: i32,
        v_dim: i32,
    ) -> i32;
    fn velox_5060_ggml_act(
        x: *const f32,
        m: i32,
        k: i64,
        q: *mut *const i8,
        d: *mut *const f32,
    ) -> i32;
    fn velox_5060_linear_ggml_from(
        xq: *const i8,
        xd: *const f32,
        m: i32,
        w: *const u8,
        ty: i32,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
        ldy: i64,
        mode: i32,
    ) -> i32;
    fn velox_5060_linear_ggml_q8(
        blob: *const u8,
        m: i32,
        w: *const u8,
        ty: i32,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
        ldy: i64,
        mode: i32,
    ) -> i32;
    fn velox_5060_gdn_step_sessions(
        qkv: *const f32,
        ab: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        windows: *const portable::Sessions,
        out: *mut f32,
        k_heads: i32,
        v_heads: i32,
        k_dim: i32,
        v_dim: i32,
        pp: *const i64,
    ) -> i32;
    fn velox_5090_conv1d_early(
        x: *const f32,
        w: *const f32,
        state_in: *const f32,
        state: *mut f32,
        out: *mut f32,
        tokens: i32,
        channels: i32,
        width: i32,
        pp: *const i64,
    ) -> i32;
    fn velox_5090_norm_gate_early(
        x: *const f32,
        weight: *const f32,
        gate: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
        offset: i32,
    ) -> i32;
    fn velox_5060_gdn_step(
        qkv: *const f32,
        ab: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        state_in: *const f32,
        state: *mut f32,
        out: *mut f32,
        tokens: i32,
        k_heads: i32,
        v_heads: i32,
        k_dim: i32,
        v_dim: i32,
        pp: *const i64,
    ) -> i32;
    fn velox_5060_linear_iq3_direct_bf16(
        xb: *const u8,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5060_linear_swiglu_iq3_direct_twin(
        xb: *const u8,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        gate_begin: i64,
        up_w: *const u8,
        up_parent_rows: i64,
        up_begin: i64,
        k: i64,
        rows: i32,
        out: *mut f32,
        outb: *mut u16,
    ) -> i32;
    fn velox_5060_linear_nvfp4_mma_bf16(
        xb: *const u8,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5060_linear_nvfp4_sliced_bf16(
        xb: *const u8,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5060_linear_rs_sliced_bf16(
        xb: *const u8,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        format: i32,
        y: *mut f32,
        ldy: i64,
    ) -> i32;
    fn velox_5060_linear_iq3_q8_pre(
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
        ldy: i64,
    ) -> i32;
    fn velox_5060_linear_rs_q8_pre(
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        format: i32,
        y: *mut f32,
        ldy: i64,
    ) -> i32;
    fn velox_5060_linear_iq3_direct(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5060_gemv(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        format: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5060_linear_skinny_rs(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        format: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5060_linear_skinny_iq3(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5060_linear_nvfp4_mma(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5060_linear_iq3_q8(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5060_linear_swiglu_iq3_q8(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        gate_begin: i64,
        up_w: *const u8,
        up_parent_rows: i64,
        up_begin: i64,
        k: i64,
        rows: i32,
        out: *mut f32,
    ) -> i32;
    fn velox_5060_linear_rs_q8(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        format: i32,
        y: *mut f32,
    ) -> i32;
}

// This branch's own kernels (rtx5090_*.cu).
extern "C" {
    fn velox_5090_linear_stream(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        fmt: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5090_linear_swiglu_stream(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        gate_begin: i64,
        up_begin: i64,
        width: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5090_matmul_small_m(x: *const f32, w: *const f32, y: *mut f32, m: i32, n: i32, k: i32) -> i32;
    fn velox_5090_matmul_tiled(x: *const f32, w: *const f32, y: *mut f32, m: i32, n: i32, k: i32) -> i32;
    fn velox_5090_linear_a4(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        input_divisor: f32,
        y: *mut f32,
    ) -> i32;
    fn velox_5090_linear_swiglu_a4(
        x: *const f32,
        m: i32,
        wg: *const u8,
        parent_rows_g: i64,
        row_begin_g: i64,
        wu: *const u8,
        parent_rows_u: i64,
        row_begin_u: i64,
        k: i64,
        rows: i32,
        input_divisor: f32,
        y: *mut f32,
    ) -> i32;
    fn velox_5090_linears_a4(x: *const f32, m: i32, k: i64, n: i32, parts: *const VeloxA4Part) -> i32;
    fn velox_5090_linears_a16_fp8(x: *const f32, m: i32, k: i64, n: i32, parts: *const VeloxStreamPart) -> i32;
    fn velox_5090_linears_stream(x: *const f32, m: i32, k: i64, n: i32, parts: *const VeloxStreamPart) -> i32;
    fn velox_5090_swiglu_down_a4(
        x: *const f32,
        m: i32,
        wg: *const u8,
        parent_rows_g: i64,
        row_begin_g: i64,
        wu: *const u8,
        parent_rows_u: i64,
        row_begin_u: i64,
        k: i64,
        rows: i32,
        input_divisor: f32,
        wd: *const u8,
        parent_rows_d: i64,
        row_begin_d: i64,
        rows_d: i32,
        input_divisor_d: f32,
        y: *mut f32,
    ) -> i32;
    fn velox_5090_linear_swiglu_a8(
        x: *const f32,
        m: i32,
        wg: *const u8,
        parent_rows_g: i64,
        row_begin_g: i64,
        wu: *const u8,
        parent_rows_u: i64,
        row_begin_u: i64,
        k: i64,
        rows: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5090_attention_full(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        head_dim: i32,
    ) -> i32;
    fn velox_5090_attention_full_seqs(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        head_dim: i32,
        seqs: i32,
    ) -> i32;
    fn velox_5090_attention_prefill(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        pos0: i32,
        scale: f32,
        fp8_pv: i32,
    ) -> i32;
    fn velox_5090_hc_lo(
        r: *mut f32,
        norm: *const f32,
        down: *const u8,
        dn: i64,
        drow0: i64,
        drows: i32,
        injw: *const u8,
        irow0: i64,
        irows: i32,
        y: *const f32,
        injp: *const f32,
        ld: i32,
        col: i32,
        xn: *mut f32,
        lo: *mut f32,
        inj: *mut f32,
        t: i32,
        streams: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    fn velox_5090_hc_premix_a8v(
        r: *mut f32,
        norm: *const f32,
        down: *const u8,
        dn: i64,
        drow0: i64,
        drows: i32,
        up: *const u8,
        un: i64,
        urow0: i64,
        rank: i32,
        injw: *const u8,
        irow0: i64,
        irows: i32,
        y: *const f32,
        injp: *const f32,
        ld: i32,
        col: i32,
        inv: *mut f32,
        inj: *mut f32,
        h: *mut f32,
        t: i32,
        streams: i32,
        dim: i32,
        eps: f32,
        a8: i32,
    ) -> i32;
    fn velox_5090_hc_mix_up(
        xn: *const f32,
        lo: *const f32,
        up: *const u8,
        un: i64,
        urow0: i64,
        rank: i32,
        h: *mut f32,
        t: i32,
        streams: i32,
        dim: i32,
    ) -> i32;
    fn velox_5090_attention_sparse_fp8(
        q: *const f32,
        k: *const u8,
        v: *const u8,
        sel: *const f32,
        sel_len: i32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        norm: f32,
        params: *const i64,
    ) -> i32;
    fn velox_5090_attention_sparse_verify_fp8(
        q: *const f32,
        k: *const u8,
        v: *const u8,
        sel: *const f32,
        sel_len: i32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        norm: f32,
        params: *const i64,
    ) -> i32;
    fn velox_5090_attention_sparse_verify_nvfp4(
        q: *const f32,
        k: *const u8,
        v: *const u8,
        sel: *const f32,
        sel_len: i32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        norm: f32,
        params: *const i64,
    ) -> i32;
    fn velox_5090_attention_sparse_nvfp4(
        q: *const f32,
        k: *const u8,
        v: *const u8,
        sel: *const f32,
        sel_len: i32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        norm: f32,
        split: i32,
        params: *const i64,
    ) -> i32;
    fn velox_5090_kv_store_nvfp4(
        k: *const f32,
        v: *const f32,
        k_cache: *mut u8,
        v_cache: *mut u8,
        tokens: i32,
        kv_heads: i32,
        head_dim: i32,
        pos0: i64,
        norm: f32,
        params: *const i64,
    ) -> i32;
    fn velox_5090_qsa_pool(
        raw: *const f32,
        weight: *const f32,
        positions: *const f32,
        pooled: *mut f32,
        block0: i32,
        blocks: i32,
        ratio: i32,
        dim: i32,
        rotary_dim: i32,
        theta: f32,
        eps: f32,
        raw_offset: i64,
        raw_stride: i64,
        pooled_offset: i64,
        pooled_stride: i64,
        bf16: i32,
        pos_delta: i64,
        axes: i32,
        params: *const i64,
        capturing: i32,
    ) -> i32;
    fn velox_5090_qsa_select_wide(
        q: *const f32,
        pooled: *const f32,
        sel: *mut f32,
        scratch: *mut f32,
        tokens: i32,
        heads: i32,
        dim: i32,
        pos0: i32,
        ratio: i32,
        budget: i32,
        pooled_offset: i64,
        pooled_stride: i64,
    ) -> i32;
    fn velox_5090_qsa_select(
        q: *const f32,
        pooled: *const f32,
        sel: *mut f32,
        scratch: *mut f32,
        tokens: i32,
        heads: i32,
        dim: i32,
        pos0: i32,
        ratio: i32,
        budget: i32,
        pooled_offset: i64,
        pooled_stride: i64,
        bf16: i32,
        grid_blocks: i32,
        params: *const i64,
    ) -> i32;
    fn velox_5090_attention_prefill_kvnvfp4(
        q: *const f32,
        k_cache: *const u8,
        v_cache: *const u8,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        pos0: i32,
        scale: f32,
        norm: f32,
    ) -> i32;
    fn velox_5090_attention_windows(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        tokens: i32,
        window: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        pos0: i32,
        scale: f32,
    ) -> i32;
    fn velox_5090_linear_a16_fp8(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5090_linear_rowsplit(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        bits: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5090_linears_a8(x: *const f32, m: i32, k: i64, n: i32, parts: *const VeloxA4Part) -> i32;
    fn velox_5090_linears_a8_mask(
        x: *const f32,
        m: i32,
        k: i64,
        n: i32,
        parts: *const VeloxA4Part,
        bf16_mask: u32,
    ) -> i32;
    fn velox_5090_gated_linear_a8_bf16(
        x: *const u16,
        weight: *const f32,
        gate: *const u16,
        m: i32,
        heads: i32,
        eps: f32,
        offset: f32,
        w: *const u8,
        parent_rows: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5090_linear_a8(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_5090_linear_a8_gate(
        x: *const f32,
        m: i32,
        w: *const u8,
        parent_rows: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
        gate: *const f32,
        goff: i64,
        gstride: i64,
    ) -> i32;
    fn velox_5090_hc_lo_a8(
        r: *mut f32,
        gain: *const f32,
        y: *const f32,
        injp: *const f32,
        ld: i32,
        col: i32,
        down: *const u8,
        parent_rows: i64,
        row_begin: i64,
        drows: i32,
        injw: *const u8,
        irow0: i64,
        irows: i32,
        xn: *mut f32,
        lo: *mut f32,
        inj: *mut f32,
        m: i32,
        streams: i32,
        dim: i32,
        eps: f32,
        write_xn: i32,
        rb: *mut u16,
        rmode: i32,
    ) -> i32;
    fn velox_5090_hc_mix_up_a8(
        xn: *const f32,
        lo: *const f32,
        up: *const u8,
        parent_rows: i64,
        urow0: i64,
        rank: i32,
        h: *mut f32,
        m: i32,
        streams: i32,
        dim: i32,
        inv: *const f32,
        gain: *const f32,
        silu_lo: i32,
        xn_bf16: i32,
    ) -> i32;
    fn velox_5090_gated_linear_a8(
        x: *const f32,
        weight: *const f32,
        gate: *const f32,
        m: i32,
        heads: i32,
        eps: f32,
        offset: f32,
        w: *const u8,
        parent_rows: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
    ) -> i32;
}

/// `VELOX_NO_HC_PREFILL`: the four-kernel hyper-connection pre-mix at prefill widths (A/B).
fn hc_prefill_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VELOX_NO_HC_PREFILL").is_none())
}

/// Activations of the hyper-connection pre-mix of up to 32 rows, `VELOX_HC_ACT`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HcVerifyAct {
    /// `exact` (default): two f16 terms each (rtx5090_hc.cu's hc5 kernels).
    Exact,
    /// `f16`: one f16 term, finer than the bf16 the other projections of a window round to.
    F16,
    /// `fp8`: E4M3, the rounding prefill widths have. No faster in service than f16 (four lanes,
    /// 1024 tok/s both) with a hundred times its rounding error.
    Fp8,
}

fn hc_verify_act() -> HcVerifyAct {
    static ON: std::sync::OnceLock<HcVerifyAct> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VELOX_HC_ACT").as_deref() {
        Ok("f16") => HcVerifyAct::F16,
        Ok("fp8") => HcVerifyAct::Fp8,
        _ => HcVerifyAct::Exact,
    })
}

/// Above this many rows the tiled SGEMM beats re-streaming weights per 8-row tile.
const SMALL_M_MAX: usize = 8;

/// Single-token `linear` stays on main's exact, bandwidth-bound GEMV. From two tokens
/// (speculative verify, short chunks) the tensor-core GEMM with rounded activations takes over
/// where the artifact allows: its 16-token tile with split-K streams the weights once.
const GEMV_MAX_M: usize = 1;

/// From this many query tokens attention uses the tensor-core prefill kernel; below it the exact
/// split-KV kernel, which is bound by reading the cache anyway.
const FLASH_MIN_TOKENS: usize = 16;

/// From this many keys the prefill kernel runs its value product in FP8 too
/// (AttnPrecision::Fp8QkFp8Pv), where f16 x f16 -> f32 MMA runs at a fraction of block-scaled
/// E4M3. RTX 5090 (2026-11-18, `bench-attn --pos0 122880 --tokens 2048 --kv-format f32`):
/// 25.3 -> 16.3 ms, 1.56x (the RTX 5090 Laptop: 59.7 -> 36.4 ms, 1.64x). Below it the f16 value
/// product stays: E4M3 softmax weights move short rows by up to a few percent, and the speed-up
/// there is negligible (Laptop end to end: 124K prefill 88.3 -> 77.4 s, <= 8K unchanged; needles
/// and greedy outputs no further from the f16 kernel than its own f16-accumulating variant).
/// RTX 5090 end to end (v3 hybrid weights, A/B/A/B, fresh server per round, no prefix reuse):
/// prefill 129K 23.4 -> 18.8 s (-19.5%), 64K 8.33 -> 7.19 s, 32K 3.27 -> 3.02 s, 8K unchanged;
/// all needles hit, greedy outputs from 32K up reworded but factually the same.
/// `VELOX_ATTN_FP8PV=0` keeps the f16 value product everywhere.
const FP8_PV_MIN_KEYS: usize = 8192;

fn fp8_pv(s: &AttnShape) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VELOX_ATTN_FP8PV").map_or(true, |v| v != "0"))
        && s.kv_len() >= FP8_PV_MIN_KEYS
        && s.kv_heads <= 8
}

/// Decode, verify and prefill over an NVFP4 cache: f16 tensor-core flash attention that decodes
/// the cache tiles in shared memory (the f32-cache prefill kernel does not read packed caches).
fn verify_nvfp4(s: &AttnShape) -> bool {
    s.kv == KvFormat::Nvfp4
        && s.head_dim == 256
        && s.heads % s.kv_heads == 0
        && s.kv_len() <= i32::MAX as usize
}

/// From this many query tokens QSA sparse attention over an FP8 or NVFP4 cache (head_dim 256, 8
/// query heads per KV head: Qwen4-35B-A3B) uses the tensor-core kernels (FP8: AttnPrecision::F16;
/// NVFP4: see [`sparse_kv`]); decode and verify widths take the f32 kernels below.
const SPARSE_MMA_MIN_TOKENS: usize = 32;

fn sparse_mma(s: &AttnShape) -> bool {
    sparse_kv(s)
        && s.head_dim == 256
        && s.heads == 8 * s.kv_heads
        && (SPARSE_MMA_MIN_TOKENS..=65535).contains(&s.tokens)
        && s.kv_len() <= i32::MAX as usize
}

/// Below `SPARSE_MMA_MIN_TOKENS` (decode, speculative verify) the same shapes take the f32 kernel of
/// rtx5090_qsa.cu (AttnPrecision::Exact): a cluster of 8 CTAs per (KV head, token) splits the
/// selection, each K/V row read once for the 8 heads of its group.
fn sparse_verify(s: &AttnShape) -> bool {
    sparse_kv(s)
        && s.head_dim == 256
        && s.heads == 8 * s.kv_heads
        && (1..SPARSE_MMA_MIN_TOKENS).contains(&s.tokens)
        && s.kv_len() <= i32::MAX as usize
}

/// velox_5090_attention_sparse_verify_{fp8,nvfp4}.
type VerifySparseFn = unsafe extern "C" fn(
    *const f32,
    *const u8,
    *const u8,
    *const f32,
    i32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
    *const i64,
) -> i32;

/// The caches the QSA sparse attention kernels read: FP8, and NVFP4 (Qwen4-35B-A3B with
/// `--kv-format nvfp4`) unless `VELOX_QSA_NVFP4=0` (the portable kernel, for A/B). Over NVFP4 the
/// verify kernel is f32 throughout (AttnPrecision::Exact) and the prefill kernel rounds Q and the
/// softmax weights to f16 as the FP8 kernel does (AttnPrecision::F16; the cached values are exact
/// in f16). `VELOX_QSA_NVFP4_F16=0` carries them as two f16 terms instead (Exact, two MMAs per
/// product: 35 ms more on a 24K prompt of Qwen4-35B-A3B).
fn sparse_kv(s: &AttnShape) -> bool {
    static NVFP4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match s.kv {
        KvFormat::Fp8 => true,
        KvFormat::Nvfp4 => *NVFP4
            .get_or_init(|| std::env::var("VELOX_QSA_NVFP4").map_or(true, |v| v != "0")),
        _ => false,
    }
}

/// `VELOX_KV_STORE_NVFP4=0`: kv_store into NVFP4 caches takes the portable kernel (A/B).
fn kv_store_nvfp4_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VELOX_KV_STORE_NVFP4").map_or(true, |v| v != "0"))
}

/// Whether the NVFP4 prefill kernel runs its exact two-term products (see [`sparse_kv`]).
fn sparse_nvfp4_split() -> bool {
    static SPLIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SPLIT.get_or_init(|| std::env::var("VELOX_QSA_NVFP4_F16").is_ok_and(|v| v == "0"))
}

/// Up to this many queries qsa_select takes rtx5090_qsa.cu's scorer and radix select.
const QSA_VERIFY_MAX_TOKENS: usize = 16;
/// From this many queries on qsa_select takes rtx5090_qsa_prefill.cu's tensor-core scorer and its
/// shared-memory pick (`VELOX_QSA_WIDE=0`: the portable pair).
const QSA_WIDE_MIN_TOKENS: usize = 1024;

fn qsa_wide(s: &QsaSelectShape) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    s.tokens >= QSA_WIDE_MIN_TOKENS
        && s.bf16
        && graph_mode() == GraphMode::None
        && *ON.get_or_init(|| std::env::var("VELOX_QSA_WIDE").map_or(true, |v| v != "0"))
}

/// Blocks the radix select keeps in registers (32 per thread of a 1024-thread CTA).
const QSA_VERIFY_MAX_BLOCKS: usize = 32 * 1024;

/// qsa_select at decode / verify widths for Qwen4-35B-A3B's indexer (4 heads of 128 channels over
/// a bf16 pooled cache whose rows are 16-byte aligned); `blocks` bounds the blocks of the call (in
/// a graph step: of every replay of the recording).
fn qsa_verify(s: &QsaSelectShape, blocks: usize) -> bool {
    (1..=QSA_VERIFY_MAX_TOKENS).contains(&s.tokens)
        && s.heads == 4
        && s.dim == 128
        && s.bf16
        && s.pooled_offset % 8 == 0
        && s.pooled_stride % 8 == 0
        && s.ratio >= 1
        && s.budget >= s.ratio
        && blocks <= QSA_VERIFY_MAX_BLOCKS
}

/// From this many tokens groupwise-integer weights (vision tower, draft models) use the bf16
/// tensor-core kernel; below it the exact portable path.
const ROWSPLIT_MIN_M: usize = 64;

/// Up to this many tokens, A16Only NVFP4 and q4/q8 weights (draft model, proposal head) use the
/// weight-streaming bf16 tensor-core kernel.
const SKINNY16_MAX_M: usize = 16;
/// Tokens per call of the NVFP4 sliced-K kernel (velox_5060_linear_nvfp4_sliced): two 16-row
/// verify windows (a 64-token tile does not fit the shared memory of a block on sm_120).
const NVFP4_SLICED_MAX_M: usize = 32;

/// q8_g32 on the skinny kernel takes up to this many rows in one pass over the weights (Qwen3-ASR
/// decodes batches of up to 32 sequences; in 16-row blocks a batch of 17 read the weights twice).
const SKINNY_RS_Q8_MAX_M: usize = 64;

/// Batched drafting (up to 6 sequences x 8-row blocks, or their 7 proposal rows each) runs the
/// skinny kernel in blocks of 16 rows up to this many rows, rather than the exact portable path.
/// Groupwise-integer weights hand over to the row-split kernel at `ROWSPLIT_MIN_M`.
const SKINNY_MAX_M: usize = 96;

/// Skinny FP8 row-scaled linears (speculative verify, drafts) take the one-kernel bf16-activation
/// path: no activation quantizer or split-K pass, and bf16 activations (finer than E4M3).
fn a16_fp8(w: &WeightView<'_, CudaBuffer>, m: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VELOX_NO_A16FP8").is_none())
        && w.format == WeightFormat::Fp8RowBf16
        && (2..=A16_FP8_MAX_M).contains(&m)
        && a16_fp8_blocks(m).all(|mb| w.k % a16_fp8_bk(mb) == 0)
}

/// Row counts of the launches `m` rows split into (blocks of A16_FP8_BLOCK_M, then the rest).
/// Each block picks its own tile, so the K check must hold for every one of them: at m = 70 the
/// 6-row tail takes the m <= 16 tile, which refuses Qwen4's k = 256 HC up (a 500 mid-CUA).
fn a16_fp8_blocks(m: usize) -> impl Iterator<Item = usize> {
    (0..m)
        .step_by(A16_FP8_BLOCK_M)
        .map(move |r0| (m - r0).min(A16_FP8_BLOCK_M))
}

/// K per stage of the tile rtx5090_a16_fp8.cu launches for `m` rows (KS x kWarpK = 64): the
/// m <= 16 tiles take 8 warps along K (512), the wider ones 2 (128). The kernel refuses any k
/// that is not a multiple of it, so a small-k matrix (Qwen4's hyper-connection up, k = 256)
/// must go elsewhere at m <= 16. The entry guard also wants k % 256.
fn a16_fp8_bk(m: usize) -> usize {
    if m <= 16 { 512 } else { 256 }
}

/// Batched speculative verify (4 sequences x 16 rows) keeps the bf16-activation path: one pass over
/// the weights. Wider passes are short prompts: under FP8 activations they take the fused prefill
/// kernels (a 66..91-token Qwen4 prompt beside three decoding lanes: 39..67 -> 27..39 ms).
const A16_FP8_MAX_M: usize = 64;
const A16_FP8_BLOCK_M: usize = 64;

/// Decode and verify widths of FP8 row-scaled weights with few rows: rtx5090_stream.cu's one-launch
/// weight-streaming kernel (bf16 activations, split K in the block). Measured at m=8 against the
/// a16-FP8 kernel: [5120,6144] 26.2 vs 35.5 us, [5120,17408] 66.7 vs 69.3; from [14336,5120] up
/// they tie (about 1.3 TB/s). NVFP4 stays on the A4 kernel ([34816,5120] 77 vs 91 us here: bf16
/// MMAs per byte double against FP8). `VELOX_NO_STREAM` turns it off.
const STREAM_MAX_M: usize = 16;
/// Rows of a batched verify pass (4 windows of 8), the widest the fused kernels take.
const BATCH_VERIFY_MAX_M: usize = 32;
const STREAM_MAX_ROWS: usize = 6144;

fn stream_format(w: &WeightView<'_, CudaBuffer>, m: usize) -> Option<i32> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VELOX_NO_STREAM").is_none()) || !(2..=STREAM_MAX_M).contains(&m) {
        return None;
    }
    (w.format == WeightFormat::Fp8RowBf16 && w.k % 64 == 0 && w.rows <= STREAM_MAX_ROWS).then_some(0)
}

/// A decode / verify SwiGLU whose gate and up are one FP8 parent range the stream kernel serves
/// as a whole (linear_swiglu_composed's single linear): the stream kernel with SwiGLU in its
/// epilogue, bit-identical to that linear then the swiglu kernel, one launch instead of two.
/// Returns (gate_begin, up_begin). `VELOX_NO_STREAM_SWIGLU` keeps the two launches (A/B).
fn stream_swiglu(
    gate: &WeightView<'_, CudaBuffer>,
    up: &WeightView<'_, CudaBuffer>,
    m: usize,
) -> Option<(usize, usize)> {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var_os("VELOX_NO_STREAM_SWIGLU").is_some())
        || gate.rows % 16 != 0
        || (m > STREAM_MAX_M && !(m <= BATCH_VERIFY_MAX_M && gate.k % 256 == 0))
    {
        return None;
    }
    let (both, _, _) = velox_core::backend::swiglu_pair(gate, up)?;
    // Past 16 rows the plain linear is the staged kernel, whose rounding is the same.
    stream_format(&both, m.min(STREAM_MAX_M))
        .filter(|&f| f == 0)
        .map(|_| (gate.row_begin, up.row_begin))
}

/// NVFP4 A4 linears up to this many tokens run the rtx5060 kernel, above it this branch's GEMM.
/// Measured (bench-linear, A4): [12288,5120] m=8 32.1 vs 36.4 us, m=128 41.6 vs 41.3; [17408,5120]
/// m=2048 427 vs 327 us.
const A4_5060_MAX_M: usize = 128;

/// One NVFP4 projection of `velox_5090_linears_a4` (C layout `VeloxA4Part`).
#[repr(C)]
struct VeloxA4Part {
    w: *const u8,
    parent_rows: i64,
    row_begin: i64,
    rows: i32,
    input_divisor: f32,
    y: *mut f32,
}

/// One FP8 projection of `velox_5090_linears_stream` (C layout `VeloxStreamPart`).
#[repr(C)]
struct VeloxStreamPart {
    w: *const u8,
    parent_rows: i64,
    row_begin: i64,
    rows: i32,
    y: *mut f32,
    ld: i64,
}

/// Projections one `velox_5090_linears_stream` launch takes (rtx5090_stream_group.cu's table).
const STREAM_GROUP_MAX_PARTS: usize = 8;

/// Whether a `linears` part joins the grouped FP8 stream launch at `m` tokens: an FP8 row-scaled
/// view `linear` would run with bf16 activations (the a16-FP8 or stream kernel), at the stream
/// kernel's widths. Grouping the projections of one input fills the GPU where each alone is too
/// small to (Qwen4 attention: q, gate, k, v and the indexer's two, 9856 rows of K 2048, m=8: 29.5
/// us in six launches). Gated to K <= `STREAM_GROUP_MAX_K` (Qwen4's hidden 2048 and its 4096-wide
/// inputs): Qwen3.8-27B's projections (K 5120) keep their measured kernels. `VELOX_NO_STREAM_GROUP`
/// keeps one launch per projection (A/B).
const STREAM_GROUP_MAX_K: usize = 4096;

fn stream_group(act: ActQuant, w: &WeightView<'_, CudaBuffer>, m: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VELOX_NO_STREAM_GROUP").is_none())
        && act == ActQuant::Bf16
        && w.format == WeightFormat::Fp8RowBf16
        && ((2..=STREAM_MAX_M).contains(&m) && w.k % 64 == 0
            || (STREAM_MAX_M + 1..=BATCH_VERIFY_MAX_M).contains(&m) && w.k % 256 == 0)
        && w.k <= STREAM_GROUP_MAX_K
}

/// VELOX_LINEARS_A4=0: every NVFP4 projection of a `linears` call quantizes x itself (A/B; one
/// shared pass is bit-identical).
fn linears_a4() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VELOX_LINEARS_A4").map_or(true, |v| v != "0"))
}

/// FP8-row projections of one input share one quantization from here (velox_5090_linears_a8;
/// prefill widths, where the quantization is a pass of its own over x).
const A8_SHARED_MIN_M: usize = 64;

/// The bf16 GDN prefill path ([`velox_core::Backend::gdn_bf16`]): qkv, z and the recurrence's
/// output stored as bf16, as ninfer stores them. A precision change, on by default since CUA replay
/// matched f32 (3 + 3 runs: points hit 173/214 both); `VELOX_GDN_BF16=0` keeps them f32.
fn gdn_bf16_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VELOX_GDN_BF16").map_or(true, |v| v != "0"))
}

/// Fused NVFP4 / FP8 SwiGLU from here (rtx5090_gemm.cu's prefill tiles start above 64 rows).
const SWIGLU_MIN_M: usize = 65;

/// Format code of the skinny kernel serving a weight at `m` tokens: NVFP4 (0) runs
/// `velox_5060_linear_skinny16`, groupwise q4/q5/q8 (4/5/8) `velox_5060_linear_skinny_rs`. Single
/// tokens: NVFP4 and q4/q8 on main's GEMV, q5 on `gemv_format`'s GEMV (on the RTX 5060 Ti the
/// sliced-K kernel won for NVFP4 projections, [5120,6144] m=1 54 vs 60 us, but not on this card;
/// it loses at m=1 for q4 [8192,5120] 82 vs 67 us and q5 [12288,5120] 123 vs 114 us).
fn skinny16_format(w: &WeightView<'_, CudaBuffer>, m: usize) -> Option<i32> {
    let max = if w.format.row_split().is_some() {
        ROWSPLIT_MIN_M - 1
    } else {
        SKINNY_MAX_M
    };
    // RTX 5090 Laptop: single-token NVFP4 stays on main's exact GEMV, which wins here unlike on
    // 36 SMs ([5120,6144] m=1 30.5 vs 33.9 us sliced-K, [17408,5120] 80.8 vs 84.9 us).
    let min = 2;
    if !(min..=max).contains(&m) {
        return None;
    }
    match w.format {
        WeightFormat::Nvfp4 if w.k % 128 == 0 && w.row_begin % 64 == 0 => Some(0),
        WeightFormat::Q4G64 => Some(4),
        WeightFormat::Q5G64 => Some(5),
        WeightFormat::Q8G32 => Some(8),
        _ => None,
    }
}

/// Single-token q5_g64 decode: the register-streaming f32 GEMV (exact activations). From two tokens
/// the tensor-core kernels win (measured: q5 [12288,5120] m=1 112 us vs 179 us skinny; m=2 184 vs
/// 183). IQ3_XXS decodes faster on its direct tensor-core kernel (m=1 205 vs 217 us GEMV).
fn gemv_format(w: &WeightView<'_, CudaBuffer>, m: usize) -> Option<i32> {
    if m != 1 {
        return None;
    }
    match w.format {
        WeightFormat::Q5G64 if w.k % 32 == 0 => Some(5),
        _ => None,
    }
}

/// Which IQ3_XXS kernel serves a 16-token block of `m` tokens: the register-direct one (codes
/// straight to registers) or the shared-memory staged one. Up to 8 tokens the direct one is faster
/// in the model (verify m=8, nsys: gate/up pair 200 us staged; down 99 vs 120 us); at 16 the staged
/// one (gate/up 239 vs 227, down 151 vs 137 us, bench-linear).
fn iq3_direct(m: usize) -> bool {
    m.min(SKINNY16_MAX_M) <= 8
}

/// bf16 weights with few rows (the GDN gate projections) past the skinny widths, and any bf16
/// weight up to a batched verify pass (the DFlash conv kernel projections, [1280, 5120]): the bf16
/// tensor-core kernel. Qwen3.8 a/b ([96, 5120]) at 1024 tokens: 228 us exact f32 (portable) -> 64
/// us; [1280, 5120] at 8 tokens: 57 -> 36 us.
fn bf16_skinny(w: &WeightView<'_, CudaBuffer>, m: usize) -> bool {
    w.format == WeightFormat::Bf16
        && m >= 2
        && (w.rows <= 256 || m <= BATCH_VERIFY_MAX_M)
        && w.k % 32 == 0
}

/// bf16 weights of many rows at prefill widths: bf16 tensor cores (rtx5060_bf16.cu; K a multiple
/// of 16, as Qwen3-VL's ViT fc2 with K = 4304).
fn bf16_mma(w: &WeightView<'_, CudaBuffer>, m: usize) -> bool {
    w.format == WeightFormat::Bf16 && m >= BF16_MMA_MIN_M && w.k % 16 == 0 && !bf16_skinny(w, m)
}

const BF16_MMA_MIN_M: usize = 64;

/// IQ3_XXS at any token count: the weight-streaming bf16 kernels (prefill in 64-token tiles).
fn skinny_iq3(w: &WeightView<'_, CudaBuffer>, m: usize) -> bool {
    w.format == WeightFormat::Iq3Xxs && m >= 1
}

/// Int8 tensor cores (ActQuant::Int8G256, ninfer's int8 prefill path): IQ3_XXS from this many
/// tokens, q4/q5 from `RS_Q8_MIN_M`. IQ3_XXS also verifies on them (2..16 tokens, a register-direct
/// int8 kernel): its codes are exact int8, so the dequantization and the activation traffic both
/// halve against the bf16 kernel (verify at 16k keys: 28.3 -> 26.6 ms per round, 2 x 8 rows 37.6 ->
/// 34.4 ms). Single tokens stay on the bf16 GEMV.
const IQ3_Q8_MIN_M: usize = 2;
const RS_Q8_MIN_M: usize = 64;

/// Format code of the int8 prefill kernel serving `w` at `m` tokens (3: IQ3_XXS, 4/5: q4/q5), when
/// its activation policy permits 8-bit activations. `VELOX_NO_Q8` turns the path off.
fn q8_format(w: &WeightView<'_, CudaBuffer>, m: usize) -> Option<i32> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VELOX_NO_Q8").is_none())
        || !matches!(w.act, ActPolicy::AllowA8 | ActPolicy::AllowA4 { .. })
        || w.k % 256 != 0
    {
        return None;
    }
    if let WeightFormat::Ggml(t) = w.format {
        // The prefill kernel copies each block from the 4-byte aligned address at or below it,
        // which stays inside the row when rows are 4-byte multiples.
        let aligned = w.k % 1024 == 0 || t.row_bytes(w.k) % 4 == 0;
        return (ggml_served(t) && m >= GGML_Q8_MIN_M && aligned).then(|| 16 + ggml_index(t));
    }
    match w.format {
        WeightFormat::Iq3Xxs if m >= IQ3_Q8_MIN_M => Some(3),
        WeightFormat::Q4G64 if m >= RS_Q8_MIN_M => Some(4),
        WeightFormat::Q5G64 if m >= RS_Q8_MIN_M => Some(5),
        _ => None,
    }
}

/// Gate / up for `ggml_swiglu_q8`: both on the int8 prefill kernels, GGML (formats from 16) and
/// at most one IQ3_XXS (3).
fn ggml_q8_pair(
    gate: &WeightView<'_, CudaBuffer>,
    up: &WeightView<'_, CudaBuffer>,
    m: usize,
) -> bool {
    match (q8_format(gate, m), q8_format(up, m)) {
        (Some(g), Some(u)) => (g >= 16 || u >= 16) && (g >= 16 || g == 3) && (u >= 16 || u == 3),
        _ => false,
    }
}

/// The int8 kernels' activation layout for a `q8_format` code (0: IQ3_XXS, 1: q4/q5).
fn q8_layout(format: i32) -> i32 {
    if format == 3 || format >= 16 {
        0
    } else {
        1
    }
}

/// Format code (4/5) of a q4/q5 part `linears` runs on the sliced-K kernel from a shared bf16
/// conversion: the widths `linear` serves with it, up to one 16-token block, K without padding.
fn rs_shared(w: &WeightView<'_, CudaBuffer>, m: usize) -> Option<i32> {
    match skinny16_format(w, m) {
        Some(f @ (4 | 5)) if m <= SKINNY16_MAX_M && w.k % 128 == 0 => Some(f),
        _ => None,
    }
}

/// The kernel `linear_bf16` runs for a view at `m` tokens, reading a bf16 twin (natural order)
/// instead of converting: the direct IQ3_XXS kernel, the q4/q5 sliced-K one and the NVFP4 sliced-K
/// one at the widths `linear` serves with them, and the NVFP4 mma GEMM at prefill widths.
#[derive(Clone, Copy)]
enum Bf16In {
    Iq3,
    Rs(i32),
    Nvfp4,
    Nvfp4Mma,
}

fn bf16_in(w: &WeightView<'_, CudaBuffer>, m: usize) -> Option<Bf16In> {
    if stream_format(w, m).is_some() {
        return None;
    }
    if nvfp4_mma(w, m) {
        return Some(Bf16In::Nvfp4Mma);
    }
    if !(1..=SKINNY16_MAX_M).contains(&m) {
        return None;
    }
    if skinny_iq3(w, m) && iq3_direct(m) {
        return Some(Bf16In::Iq3);
    }
    if let Some(f) = rs_shared(w, m) {
        return Some(Bf16In::Rs(f));
    }
    (skinny16_format(w, m) == Some(0) && w.k % 512 == 0).then_some(Bf16In::Nvfp4)
}

/// Whether `linears` writes this part in place at `m` tokens: int8 parts (which share one
/// quantization per layout), q4/q5 sliced-K ones (which share one bf16 conversion) and bf16
/// few-row ones.
fn linears_in_place(w: &WeightView<'_, CudaBuffer>, m: usize) -> bool {
    q8_format(w, m).is_some()
        || rs_shared(w, m).is_some()
        || bf16_skinny(w, m)
        || ggml_mmvq(w, m).is_some()
}

/// NVFP4 views the FP4-activation path does not serve (A16-only, or not 128-row aligned) from
/// this many tokens: the tiled bf16 tensor-core kernel (ninfer's prefill kernel and schedule).
/// Below, the sliced-K kernel in 16-token blocks.
const NVFP4_MMA_MIN_M: usize = 33;

fn nvfp4_mma(w: &WeightView<'_, CudaBuffer>, m: usize) -> bool {
    let a4 = matches!(w.act, ActPolicy::AllowA4 { .. }) && w.row_begin % 128 == 0 && w.k % 128 == 0;
    w.format == WeightFormat::Nvfp4 && w.k % 64 == 0 && m >= NVFP4_MMA_MIN_M && !a4
}

/// Decode windows up to this many tokens run the GDN step kernel (ninfer's recurrent layout:
/// vector loads of the state, 4 rows per warp); `VELOX_GDN_STEP_MAX_T` overrides it for tuning.
fn gdn_step_max_t() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("VELOX_GDN_STEP_MAX_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
    })
}

/// Whether the step kernel serves `s` with `qkv` (its window row 0 must be 16-byte aligned): the
/// kernel's own shape contract, checked here so a graph step stages its pointers once.
fn gdn_step(qkv: &CudaBuffer, s: &velox_core::backend::GdnShape) -> bool {
    (1..=gdn_step_max_t()).contains(&s.tokens)
        && matches!(s.k_dim, 32 | 64 | 128)
        && s.v_dim % 16 == 0
        && s.k_heads > 0
        && s.v_heads % s.k_heads == 0
        && s.qkv_width() % 4 == 0
        && (qkv.as_ptr() as usize + s.row0 * s.qkv_width() * 4) % 16 == 0
}

/// From this many tokens GGML weights run the int8 prefill kernel (Int8G256 activations, the q8
/// path's format 16 + type); below, the per-32 kernels of `ggml_mmvq`.
const GGML_Q8_MIN_M: usize = 17;

/// From this many tokens (rtx5060_ggml.cu mma_min_m, VELOX_GGML_MMA_MIN unset) the decode-width
/// GGML linears run on int8 tensor cores instead of dp4a.
const GGML_MMA_MIN_M: usize = 5;

/// Types rtx5060_ggml.cu decodes at every width: the first nine of `GgmlType::ALL` (q2_k ..
/// iq4_xs) and IQ1_S (dp4a up to 16 tokens, the int8 prefill kernel above). IQ4_NL runs its dp4a kernel up to 16 tokens (`ggml_mmvq`) and the MoE kernels; Q2_0
/// only the MoE kernels; the rest (q6_k, q8_0) the portable kernels.
fn ggml_served(t: velox_core::ggml::GgmlType) -> bool {
    ggml_index(t) < 9 || t == velox_core::ggml::GgmlType::Iq1S
}

fn ggml_index(t: velox_core::ggml::GgmlType) -> i32 {
    velox_core::ggml::GgmlType::ALL
        .iter()
        .position(|&x| x == t)
        .map_or(0, |i| i as i32)
}

/// The GGML type code (`GgmlType::ALL` order) of a weight rtx5060_ggml.cu serves at `m` tokens
/// (int8 activations per 32 values: dp4a up to 4 tokens, int8 tensor cores from 5, prefill
/// included): AllowA8 (the importer's policy for GGML matrices), K a multiple of 1024 so two
/// blocks of a row start 4-byte aligned for every block size. The dp4a kernel (up to 4 tokens)
/// also takes K a multiple of 256 whose rows are 16-byte multiples (Qwen3.8-Flash-Next's 2560).
/// IQ4_NL (32-value blocks) runs the dp4a kernel at every width up to 16 tokens, K a multiple of
/// 256: model widths, not the narrow layers (K 32 / 64) of small test stacks, whose exact
/// reference the int8 rounding would push past the end-to-end tolerance.
fn ggml_mmvq(w: &WeightView<'_, CudaBuffer>, m: usize) -> Option<i32> {
    let WeightFormat::Ggml(t) = w.format else {
        return None;
    };
    let a8 = matches!(w.act, ActPolicy::AllowA8 | ActPolicy::AllowA4 { .. });
    if t == velox_core::ggml::GgmlType::Iq4Nl {
        return (a8 && (1..GGML_Q8_MIN_M).contains(&m) && w.k % 256 == 0).then(|| ggml_index(t));
    }
    let dp4a_rows = m < GGML_MMA_MIN_M && w.k % 256 == 0 && t.row_bytes(w.k) % 16 == 0;
    if !ggml_served(t) || !(1..GGML_Q8_MIN_M).contains(&m) || (w.k % 1024 != 0 && !dp4a_rows) || !a8
    {
        return None;
    }
    velox_core::ggml::GgmlType::ALL
        .iter()
        .position(|&x| x == t)
        .map(|i| i as i32)
}

/// One `Int8G32` quantization of a GGML linear's input (velox_5060_ggml_act), shared by every GGML
/// part reading the same `x` at the same K.
struct GgmlAct {
    q: *const i8,
    d: *const f32,
    k: usize,
}

impl GgmlAct {
    fn new(x: &CudaBuffer, m: usize, k: usize) -> Result<Self> {
        let (mut q, mut d) = (std::ptr::null(), std::ptr::null());
        // SAFETY: x holds m * k values (the caller's linear checks); the shim writes its scratch.
        status(
            unsafe { velox_5060_ggml_act(x.as_ptr(), to_i32("m", m)?, k as i64, &mut q, &mut d) },
            "rtx5060 ggml act",
        )?;
        Ok(GgmlAct { q, d, k })
    }

    /// `y[t * ldy + r]` for the view's rows (mode 1: `silu(y) * ..`, a SwiGLU's up projection).
    fn run(
        &self,
        w: &WeightView<'_, CudaBuffer>,
        ty: i32,
        m: usize,
        y: *mut f32,
        ldy: usize,
        mode: i32,
    ) -> Result<()> {
        // SAFETY: the caller checked y's extent for m rows of stride ldy; the blob matches m, k.
        status(
            unsafe {
                velox_5060_linear_ggml_from(
                    self.q,
                    self.d,
                    to_i32("m", m)?,
                    w.buf.as_ptr().cast::<u8>(),
                    ty,
                    w.k as i64,
                    w.row_begin as i64,
                    to_i32("rows", w.rows)?,
                    y,
                    ldy as i64,
                    mode,
                )
            },
            "rtx5060 linear ggml",
        )
    }
}

pub struct Rtx5090Kernels;

// ---- DSpine2 (kernels/rtx5090_dspine2.cu) ----

#[repr(C)]
struct VeloxTwMat {
    base: *const u8,
    n: i64,
    k: i64,
    row_begin: i64,
}

#[repr(C)]
struct VeloxTwTable {
    base: *const u8,
    format: i32,
    scale_off: i64,
}

/// Mirrors TwArgs in rtx5090_dspine2.cu.
#[repr(C)]
struct VeloxTailWalk {
    emb: VeloxTwTable,
    head: VeloxTwTable,
    meta: *mut f32,
    tok: i32,
    conf: i32,
    hn: *const f32,
    cand: *const f32,
    w_h: *const f32,
    w_embed: *const f32,
    gate_up: VeloxTwMat,
    down: VeloxTwMat,
    g: *mut f32,
    steps: i32,
    eps: f32,
}

extern "C" {
    fn velox_5090_dsp2_tail_walk(p: *const VeloxTailWalk) -> i32;
}

/// An NVFP4 `[rows, k]` view for the tail walk.
fn tw_mat(w: &WeightView<'_, CudaBuffer>, rows: usize, k: usize, what: &str) -> Result<VeloxTwMat> {
    if w.format != WeightFormat::Nvfp4 || w.rows != rows || w.k != k || k % 64 != 0 {
        return Err(Error::Unsupported(format!(
            "dspine2 tail_walk: {what} is {} [{}, {}], needs nvfp4 [{rows}, {k}]",
            w.format.name(),
            w.rows,
            w.k
        )));
    }
    Ok(VeloxTwMat {
        base: w.buf.as_ptr().cast::<u8>(),
        n: w.parent_rows as i64,
        k: w.k as i64,
        row_begin: w.row_begin as i64,
    })
}

fn tw_table(t: &WeightView<'_, CudaBuffer>, dim: usize) -> Result<VeloxTwTable> {
    let (base, format, k, scale_off) = velox_cuda::dspine2_table(t)?;
    if k as usize != dim {
        return Err(Error::Unsupported("dspine2 tail_walk: table width".into()));
    }
    Ok(VeloxTwTable {
        base,
        format,
        scale_off,
    })
}

fn tw_need(b: &CudaBuffer, n: usize, what: &str) -> Result<()> {
    if b.len() < n {
        return Err(Error::Shape(format!("dspine2 tail_walk: {what} holds {} < {n}", b.len())));
    }
    Ok(())
}

impl Rtx5090Kernels {
    fn dspine2_tail_walk(&self, op: &mut Dsp2Op<'_, CudaBuffer>) -> Result<()> {
        let Dsp2Op::TailWalk {
            embed,
            head,
            meta,
            tok,
            conf,
            hn,
            cand,
            n_cand,
            w_h,
            w_embed,
            gate_up,
            down,
            scratch,
            steps,
            dim,
            eps,
        } = op
        else {
            return Err(Error::Unsupported("dspine2: not a tail walk".into()));
        };
        let (dim, steps) = (*dim, *steps);
        if dim != 2048 || *n_cand != 1024 || !(1..=8).contains(&steps) {
            return Err(Error::Unsupported("dspine2 tail_walk: shape".into()));
        }
        let args = VeloxTailWalk {
            emb: tw_table(embed, dim)?,
            head: tw_table(head, dim)?,
            meta: meta.as_mut_ptr(),
            tok: to_i32("tail_walk tok", *tok)?,
            conf: to_i32("tail_walk conf", *conf)?,
            hn: hn.as_ptr(),
            cand: cand.as_ptr(),
            w_h: w_h.as_ptr(),
            w_embed: w_embed.as_ptr(),
            gate_up: tw_mat(gate_up, 4 * dim, 2 * dim, "gate_up")?,
            down: tw_mat(down, dim, 2 * dim, "down")?,
            g: scratch.as_mut_ptr(),
            steps: steps as i32,
            eps: *eps,
        };
        tw_need(meta, (*tok + steps + 1).max(*conf + steps), "meta")?;
        tw_need(hn, steps * dim, "hn")?;
        tw_need(cand, steps * *n_cand, "cand")?;
        tw_need(scratch, velox_core::dspine2::TAIL_WALK_SCRATCH, "scratch")?;
        // SAFETY: extents checked above; the views' payloads were checked at load.
        status(unsafe { velox_5090_dsp2_tail_walk(&args) }, "dspine2 tail_walk")
    }
}

/// One layer for `velox_5090_vit_layer` (kernels/rtx5090_vit.cu): parent payload pointers and
/// view offsets of the FP8 matrices, f32 vectors.
#[repr(C)]
struct VeloxVitLayer {
    ln1_w: *const f32,
    ln1_b: *const f32,
    qkv_w: *const u8,
    qkv_parent_rows: i64,
    qkv_row_begin: i64,
    q_b: *const f32,
    k_b: *const f32,
    v_b: *const f32,
    out_w: *const u8,
    out_parent_rows: i64,
    out_row_begin: i64,
    out_b: *const f32,
    ln2_w: *const f32,
    ln2_b: *const f32,
    fc1_w: *const u8,
    fc1_parent_rows: i64,
    fc1_row_begin: i64,
    fc1_b: *const f32,
    fc2_w: *const u8,
    fc2_parent_rows: i64,
    fc2_row_begin: i64,
    fc2_b: *const f32,
}

extern "C" {
    fn velox_5090_vit_scratch(tokens: i32, hidden: i32, heads: i32, inter: i32) -> i64;
    #[allow(clippy::too_many_arguments)]
    fn velox_5090_vit_layer(
        x: *mut f32,
        l: *const VeloxVitLayer,
        rows: i32,
        seqs: i32,
        hidden: i32,
        heads: i32,
        inter: i32,
        eps: f32,
        scratch: *mut std::ffi::c_void,
        scratch_bytes: i64,
        rope_table: *const f32,
        rotary: i32,
    ) -> i32;
}

/// Whether the fused encoder layer serves `vit_layers` (`VELOX_VIT_FUSED=0` turns it off, for
/// comparisons with the composed path).
fn vit_fused() -> bool {
    std::env::var("VELOX_VIT_FUSED").map_or(true, |v| v != "0")
}

impl Rtx5090Kernels {
    /// The fused encoder layers: vit_layers, or vit_layers_rope with `rope` (its table and
    /// rotary dims).
    fn vit_run(
        &self,
        x: &mut CudaBuffer,
        layers: &[VitLayer<'_, CudaBuffer>],
        s: VitShape,
        rope: Option<(&CudaBuffer, usize)>,
        scratch: &mut [CudaBuffer],
    ) -> Result<()> {
        let [buf] = scratch else {
            return Err(Error::Shape(format!(
                "fused vit_layers: {} scratch buffers, expected 1",
                scratch.len()
            )));
        };
        let (h, inter) = (s.hidden, s.intermediate);
        for l in layers {
            let (q, k, v) = (
                fp8_view(&l.q, h, h, "q")?,
                fp8_view(&l.k, h, h, "k")?,
                fp8_view(&l.v, h, h, "v")?,
            );
            // q, k and v run as one GEMM over adjacent rows of one parent.
            if q.0 != k.0 || k.0 != v.0 || k.2 != q.2 + h as i64 || v.2 != k.2 + h as i64 {
                return Err(Error::Unsupported(
                    "fused vit_layers: q, k, v are not adjacent rows of one parent".into(),
                ));
            }
            let (out, fc1, fc2) = (
                fp8_view(&l.out, h, h, "out")?,
                fp8_view(&l.fc1, inter, h, "fc1")?,
                fp8_view(&l.fc2, h, inter, "fc2")?,
            );
            let c = VeloxVitLayer {
                ln1_w: l.norm1.0.as_ptr(),
                ln1_b: l.norm1.1.as_ptr(),
                qkv_w: q.0,
                qkv_parent_rows: q.1,
                qkv_row_begin: q.2,
                q_b: l.q_bias.as_ptr(),
                k_b: l.k_bias.as_ptr(),
                v_b: l.v_bias.as_ptr(),
                out_w: out.0,
                out_parent_rows: out.1,
                out_row_begin: out.2,
                out_b: l.out_bias.as_ptr(),
                ln2_w: l.norm2.0.as_ptr(),
                ln2_b: l.norm2.1.as_ptr(),
                fc1_w: fc1.0,
                fc1_parent_rows: fc1.1,
                fc1_row_begin: fc1.2,
                fc1_b: l.fc1_bias.as_ptr(),
                fc2_w: fc2.0,
                fc2_parent_rows: fc2.1,
                fc2_row_begin: fc2.2,
                fc2_b: l.fc2_bias.as_ptr(),
            };
            // SAFETY: CudaBackend validated x against the shape; the scratch is the size
            // vit_scratch asked for (the kernel checks it again); the views were checked above.
            status(
                unsafe {
                    velox_5090_vit_layer(
                        x.as_mut_ptr(),
                        &c,
                        to_i32("tokens", s.tokens)?,
                        to_i32("seqs", s.seqs)?,
                        to_i32("hidden", h)?,
                        to_i32("heads", s.heads)?,
                        to_i32("intermediate", inter)?,
                        s.eps,
                        buf.as_mut_ptr().cast(),
                        (buf.len() * 4) as i64,
                        rope.map_or(std::ptr::null(), |(t, _)| t.as_ptr()),
                        rope.map_or(0, |(_, r)| r as i32),
                    )
                },
                "rtx5090 vit_layer",
            )?;
        }
        Ok(())
    }
}

/// An FP8 row-scaled view's (parent payload, parent rows, first row), checked for `rows` x `k`.
fn fp8_view(w: &WeightView<'_, CudaBuffer>, rows: usize, k: usize, what: &str) -> Result<(*const u8, i64, i64)> {
    if w.format != WeightFormat::Fp8RowBf16 || w.rows != rows || w.k != k {
        return Err(Error::Unsupported(format!(
            "fused vit_layers: {what} is {} [{}, {}], needs fp8_e4m3fn_row_bf16 [{rows}, {k}]",
            w.format.name(),
            w.rows,
            w.k
        )));
    }
    Ok((w.buf.as_ptr().cast::<u8>(), w.parent_rows as i64, w.row_begin as i64))
}

impl Rtx5090Kernels {
    /// SwiGLU over separate gate / up parents at prefill widths, GGML and at most one of them
    /// IQ3_XXS (GGUF imports keep GGML blocks but turn IQ3_XXS planar): one GEMM into `out`, the
    /// GGML one second with SwiGLU in its epilogue (gate first: silu(out) * up; up first: silu(gate)
    /// * out), both from one int8 quantization of `x` (or from `x` itself when `twin` is set: an
    /// int8 twin in layout 0).
    fn ggml_swiglu_q8(
        &self,
        x: &CudaBuffer,
        twin: Option<()>,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        out: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        let (Some(fg), Some(fu)) = (q8_format(gate, m), q8_format(up, m)) else {
            return Err(Error::Unsupported("ggml swiglu q8 views".into()));
        };
        let (mi, rows, k) = (to_i32("m", m)?, to_i32("rows", gate.rows)?, gate.k as i64);
        let blob = match twin {
            Some(()) => x.as_ptr().cast::<u8>(),
            None => {
                // SAFETY: x holds m * k values (CudaBackend::linear_swiglu checked the views).
                status(
                    unsafe { velox_5060_q8_quantize(x.as_ptr(), mi, k, 0) },
                    "rtx5060 q8 quantize",
                )?;
                std::ptr::null()
            }
        };
        let order = if fu == 3 {
            [(up, fu, 0), (gate, fg, 2)]
        } else {
            [(gate, fg, 0), (up, fu, 1)]
        };
        for (w, f, mode) in order {
            let (wp, rb) = (w.buf.as_ptr().cast::<u8>(), w.row_begin as i64);
            // SAFETY: out holds m * rows values (checked by the caller); the activations match m, k.
            let code = unsafe {
                match (f, twin) {
                    (3, Some(())) => velox_5060_linear_iq3_q8_from(
                        blob,
                        mi,
                        wp,
                        w.parent_rows as i64,
                        k,
                        rb,
                        rows,
                        out.as_mut_ptr(),
                        rows as i64,
                    ),
                    (3, None) => velox_5060_linear_iq3_q8_pre(
                        mi,
                        wp,
                        w.parent_rows as i64,
                        k,
                        rb,
                        rows,
                        out.as_mut_ptr(),
                        rows as i64,
                    ),
                    _ => velox_5060_linear_ggml_q8(
                        blob,
                        mi,
                        wp,
                        f - 16,
                        k,
                        rb,
                        rows,
                        out.as_mut_ptr(),
                        rows as i64,
                        mode,
                    ),
                }
            };
            status(code, "rtx5060 linear_swiglu ggml q8")?;
        }
        Ok(())
    }
}

extern "C" {
    fn velox_5060_moe_scratch(rows: i32, k: i32, width: i32, hidden: i32) -> i64;
    fn velox_5060_linear_bf16_mma(
        x: *const f32,
        m: i32,
        w: *const u16,
        k: i64,
        row_begin: i64,
        rows: i32,
        y: *mut f32,
        ldy: i64,
    ) -> i32;
    fn velox_5060_moe_grouped_scratch(
        rows: i32,
        k: i32,
        width: i32,
        hidden: i32,
        experts: i32,
        g256: i32,
    ) -> i64;
    #[allow(clippy::too_many_arguments)]
    fn velox_5060_moe_grouped(
        x: *const f32,
        ids: *const f32,
        wts: *const f32,
        records: *const u8,
        slots: *const u8,
        map: *const f32,
        record_bytes: i64,
        slot_bytes: i64,
        up_type: i32,
        gate_off: i64,
        up_off: i64,
        down_type: i32,
        down_off: i64,
        width: i32,
        hidden: i32,
        rows: i32,
        k: i32,
        experts: i32,
        y: *mut f32,
        scratch: *mut f32,
        g256: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_5060_moe_experts(
        x: *const f32,
        ids: *const f32,
        wts: *const f32,
        records: *const u8,
        slots: *const u8,
        map: *const f32,
        record_bytes: i64,
        slot_bytes: i64,
        up_type: i32,
        gate_off: i64,
        up_off: i64,
        down_type: i32,
        down_off: i64,
        width: i32,
        hidden: i32,
        rows: i32,
        k: i32,
        y: *mut f32,
        scratch: *mut f32,
    ) -> i32;
}

/// Most rows the decode MoE kernels take (decode and verify windows); larger chunks run the
/// kernels grouped by expert.
const MOE_DECODE_MAX: usize = 16;

/// From this many rows the grouped MoE kernels take Int8G256 activations and the per-expert pre2
/// tile (rtx5060_ggml.cu moe_pre2_kernel: weights decoded straight into the A fragments, int32
/// sums scaled once per super-block), as the dense GGML linears do at prefill widths; below it the
/// Int8G32 grouped kernel. `VELOX_MOE_G32=1` keeps every width on Int8G32 (A/B).
const MOE_G256_MIN_ROWS: usize = 64;

/// Whether `moe_experts` runs the Int8G256 path at `rows` (types 0..=8 of GgmlType::ALL, K a
/// multiple of 256; the kernel's own checks, so it cannot refuse after the declaration).
fn moe_g256(bank: &ExpertBank<'_, CudaBuffer>, rows: usize) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("VELOX_MOE_G32").is_ok_and(|v| v == "1"))
        || rows < MOE_G256_MIN_ROWS
        || bank.hidden() % 256 != 0
        || bank.width() % 256 != 0
        || bank.record_bytes % 4 != 0
        || bank.slot_bytes % 4 != 0
    {
        return false;
    }
    matches!(moe_types(bank, rows), Some((tu, td)) if tu <= 8 && td <= 8)
}

extern "C" {
    fn velox_5060_moe_nvfp4_scratch(
        rows: i32,
        k: i32,
        width: i32,
        hidden: i32,
        experts: i32,
        mode: i32,
    ) -> i64;
    #[allow(clippy::too_many_arguments)]
    fn velox_5060_moe_nvfp4(
        x: *const f32,
        ids: *const f32,
        wts: *const f32,
        records: *const u8,
        slots: *const u8,
        map: *const f32,
        record_bytes: i64,
        slot_bytes: i64,
        gate_off: i64,
        up_off: i64,
        down_off: i64,
        width: i32,
        hidden: i32,
        rows: i32,
        k: i32,
        experts: i32,
        mode: i32,
        y: *mut f32,
        scratch: *mut f32,
    ) -> i32;
}

/// Most rows rtx5060_moe_nvfp4.cu's GEMV kernels (exact activations) take; larger chunks run
/// grouped by expert on tensor cores (bf16 activations).
const MOE_NVFP4_DECODE_MAX: usize = 32;

/// Most rows rtx5060_moe_nvfp4.cu's exact per-expert GEMVs take; wider verify windows stream on
/// tensor cores.
const MOE_NVFP4_SMALL_MAX: usize = 4;

/// rtx5060_moe_nvfp4.cu's mode for `rows`: 0 a GEMV per routed pair (decode), 1 the GEMVs per
/// routed expert over its pairs (small verify windows), 3 persistent tensor-core streams over the
/// routed experts (verify windows), 2 grouped on tensor cores (prefill). Modes 0 and 1 keep
/// activations exact, 2 and 3 round them to bf16.
fn moe_nvfp4_mode(rows: usize) -> i32 {
    match rows {
        0 | 1 => 0,
        r if r <= MOE_NVFP4_SMALL_MAX => 1,
        r if r <= MOE_NVFP4_DECODE_MAX => 3,
        _ => 2,
    }
}

extern "C" {
    fn velox_5090_moe_verify_scratch(
        rows: i32,
        k: i32,
        width: i32,
        hidden: i32,
        experts: i32,
        a4: i32,
    ) -> i64;
    #[allow(clippy::too_many_arguments)]
    fn velox_5090_moe_verify(
        x: *const f32,
        ids: *const f32,
        wts: *const f32,
        records: *const u8,
        slots: *const u8,
        map: *const f32,
        record_bytes: i64,
        slot_bytes: i64,
        gate_off: i64,
        up_off: i64,
        down_off: i64,
        width: i32,
        hidden: i32,
        rows: i32,
        k: i32,
        experts: i32,
        a4: i32,
        gate_up_divisor: f32,
        down_divisor: f32,
        y: *mut f32,
        scratch: *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_5090_moe_verify_shared(
        x: *const f32,
        ids: *const f32,
        wts: *const f32,
        records: *const u8,
        slots: *const u8,
        map: *const f32,
        record_bytes: i64,
        slot_bytes: i64,
        gate_off: i64,
        up_off: i64,
        down_off: i64,
        width: i32,
        hidden: i32,
        rows: i32,
        k: i32,
        experts: i32,
        a4: i32,
        gate_up_divisor: f32,
        down_divisor: f32,
        shared_w: *const u8,
        shared_parent_rows: i64,
        shared_row_begin: i64,
        shared_k: i32,
        mid: *const f32,
        gate: *const f32,
        goff: i64,
        gstride: i64,
        y: *mut f32,
        scratch: *mut f32,
        logits: *const f32,
        row_len: i32,
        counts: *mut f32,
        phase: i32,
        live: *const f32,
    ) -> i32;
}

/// Most route slots per row rtx5090_moe_verify.cu takes.
const MOE_VERIFY_MAX_K: usize = 64;

/// The shared expert width rtx5090_moe_verify.cu's shared warps take (Qwen4, Qwen3.6-A3B: 512).
const MOE_SHARED_K: usize = 512;

/// Whether `moe_experts_shared` runs fused for these operands: the verify kernel serves the bank
/// (moe_verify, at most MOE_VERIFY_MAX_K slots) and the shared down is an FP8 row-scaled
/// [hidden, 512] view that `linear` would run with bf16 activations at `rows` (what the shared warps
/// round mid to). The shared expert's down then runs in two more warps of each routed down block
/// (NInfer's vector_down with DecodeSharedDown) instead of its own launch, and the gated sum in
/// the down epilogue. `VELOX_NO_MOE_SHARED` keeps the composed ops (A/B).
fn moe_shared(
    down_act: ActQuant,
    bank: &ExpertBank<'_, CudaBuffer>,
    shared: &MoeSharedDown<'_, CudaBuffer>,
    rows: usize,
    k: usize,
) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let d = &shared.down;
    *ON.get_or_init(|| std::env::var_os("VELOX_NO_MOE_SHARED").is_none())
        && moe_verify(bank, rows).is_some()
        && k <= MOE_VERIFY_MAX_K
        && d.format == WeightFormat::Fp8RowBf16
        && d.k == MOE_SHARED_K
        && d.rows == bank.hidden()
        && down_act == ActQuant::Bf16
        && shared.shape.rows == rows
        && shared.shape.dim == bank.hidden()
}

/// Whether the fused op also routes (rtx5090_moe_verify.cu's route kernel ranks the logits as
/// moe_route does, bit for bit): experts <= 512, k <= 32, besides moe_shared.
/// `VELOX_NO_MOE_ROUTE_FUSE` keeps moe_route as its own launch (A/B).
fn moe_route_fused(route: MoeRouteShape) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VELOX_NO_MOE_ROUTE_FUSE").is_none())
        && route.experts <= MOE_ROUTE_FUSE_MAX_EXPERTS
        && route.k <= MOE_ROUTE_FUSE_MAX_K
        && route.row_len >= route.experts
}

/// Experts and route slots rtx5090_moe_verify.cu's in-kernel top-k takes (16 logits per lane).
const MOE_ROUTE_FUSE_MAX_EXPERTS: usize = 512;
const MOE_ROUTE_FUSE_MAX_K: usize = 32;

/// rtx5090_moe_verify.cu's activation rounding for `bank` at `rows` rows, or None when it does
/// not cover them: verify windows (2..32 rows) of NVFP4 banks with hidden a multiple of 1024 up to
/// 4096 and width 512 or 1024. NVFP4 activations when gate/up and down both allow A4 (x and the SwiGLU
/// product each with its own divisor), exact f32 activations otherwise.
fn moe_verify(bank: &ExpertBank<'_, CudaBuffer>, rows: usize) -> Option<ActQuant> {
    let (h, w) = (bank.hidden(), bank.width());
    let covered = (2..=MOE_NVFP4_DECODE_MAX).contains(&rows)
        && moe_nvfp4(bank, rows)
        && bank.experts <= 4096
        && h % 1024 == 0
        && (1024..=4096).contains(&h)
        && (w == 512 || w == 1024);
    if !covered {
        return None;
    }
    // NVFP4 needs both inputs allowed: x's divisor is reported, down's comes from bank.down_act
    // (ExpertBank::down_quant).
    Some(match (bank.act, bank.down_act) {
        (ActPolicy::AllowA4 { divisor }, ActPolicy::AllowA4 { .. }) => ActQuant::Nvfp4 { divisor },
        _ => ActQuant::Exact,
    })
}

extern "C" {
    fn velox_5090_moe_prefill_scratch(
        rows: i32,
        k: i32,
        width: i32,
        hidden: i32,
        experts: i32,
    ) -> i64;
    fn velox_5090_moe_prefill_device(p: *const u8) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_5090_moe_prefill(
        x: *const f32,
        ids: *const f32,
        wts: *const f32,
        records: *const u8,
        slots: *const u8,
        map: *const f32,
        record_bytes: i64,
        slot_bytes: i64,
        slot_count: i32,
        gate_off: i64,
        up_off: i64,
        down_off: i64,
        width: i32,
        hidden: i32,
        rows: i32,
        k: i32,
        experts: i32,
        gate_up_divisor: f32,
        down_divisor: f32,
        y: *mut f32,
        scratch: *mut f32,
        add: i32,
    ) -> i32;
}

/// Most route slots per row rtx5090_moe_prefill.cu takes.
const MOE_PREFILL_MAX_K: usize = 64;

/// Whether velox_5090_linear_a8_gate serves `w` at `m` rows as `linear` runs it (FP8 row-scaled
/// weights on the FP8 GEMM's prefill tiles: m above its skinny kernels, kSmallMaxM = 64).
fn row_gate_a8(act: ActQuant, w: &WeightView<'_, CudaBuffer>, m: usize) -> bool {
    act == ActQuant::Fp8Row && w.format == WeightFormat::Fp8RowBf16 && m > 64 && w.k % 64 == 0
}

/// (gate/up divisor, down divisor) when rtx5090_moe_prefill.cu's native FP4 x FP4 grouped GEMMs
/// cover `bank` at `rows` rows: prefill widths (rows > 16) of NVFP4 banks [512, 2048] whose
/// gate/up and down inputs both allow A4, matrices 16-byte aligned in their records, and the
/// records in device memory, or in system RAM served by the staging tier (the kernels read every
/// expert with TMA, which streams mapped system RAM slowly, so experts without a slot are first
/// copied to device buffers; velox_moe_stage.cuh). The rounding
/// (ActQuant::Nvfp4, each input with its own divisor) depends on the bank only, never on the
/// placement of experts at run time.

fn moe_prefill(bank: &ExpertBank<'_, CudaBuffer>, rows: usize) -> Option<(f32, f32)> {
    let (ActPolicy::AllowA4 { divisor }, ActPolicy::AllowA4 { divisor: down }) =
        (bank.act, bank.down_act)
    else {
        return None;
    };
    // `VELOX_NO_MOE_PREFILL_A4`: prefill keeps bf16 activations (rtx5060_moe_nvfp4.cu), as
    // before this kernel; for accuracy comparisons.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VELOX_NO_MOE_PREFILL_A4").is_none()) {
        return None;
    }
    let aligned = |m: &velox_core::ExpertMatrix| m.offset % 16 == 0;
    let covered = rows > MOE_NVFP4_DECODE_MAX
        && rows <= (1 << 20)
        && moe_nvfp4(bank, rows)
        && aligned(&bank.gate)
        && aligned(&bank.up)
        && aligned(&bank.down)
        && bank.width() == 512
        && bank.hidden() == 2048
        && bank.experts <= 1024
        && bank.slot_count <= i32::MAX as usize
        && {
            // Once per process, when workspaces are first sized, so the budget counts buffers of
            // its own.
            velox_cuda::reserve_moe_stage(bank);
            // SAFETY: a pointer attribute query; the records are not dereferenced.
            unsafe { velox_5090_moe_prefill_device(bank.records.as_ptr().cast()) != 0 }
        };
    covered.then_some((divisor, down))
}

/// Whether rtx5060_moe_nvfp4.cu covers `bank`: NVFP4 gate, up and down (any activation policy:
/// the kernels keep activations exact or round them to bf16), within the launcher's limits so
/// moe_experts_act never reports a rounding the portable fallback would not apply.
fn moe_nvfp4(bank: &ExpertBank<'_, CudaBuffer>, rows: usize) -> bool {
    let nv = |m: &velox_core::ExpertMatrix| m.format == WeightFormat::Nvfp4 && m.offset % 4 == 0;
    rows > 0
        && nv(&bank.gate)
        && nv(&bank.up)
        && nv(&bank.down)
        && bank.record_bytes % 16 == 0
        && bank.slot_bytes % 16 == 0
        && bank.experts <= 6144
}

/// (gate/up type, down type) of rtx5060_ggml.cu's MoE kernels for `bank` at `rows` rows: GGML
/// experts of the served types, Q2_0 or IQ4_NL, 8-bit activations allowed.
fn moe_types(bank: &ExpertBank<'_, CudaBuffer>, rows: usize) -> Option<(i32, i32)> {
    let ty = |f: WeightFormat| match f {
        WeightFormat::Ggml(t) if ggml_index(t) <= 10 => Some(ggml_index(t)),
        _ => None,
    };
    if rows == 0
        || !matches!(bank.act, ActPolicy::AllowA8 | ActPolicy::AllowA4 { .. })
        || bank.gate.format != bank.up.format
    {
        return None;
    }
    // The kernels stage rows with 4-byte loads.
    let aligned =
        |m: &velox_core::ExpertMatrix| m.format.payload_bytes(1, m.k) % 4 == 0 && m.offset % 4 == 0;
    if !(aligned(&bank.gate) && aligned(&bank.up) && aligned(&bank.down)) {
        return None;
    }
    Some((ty(bank.gate.format)?, ty(bank.down.format)?))
}

fn or_fallback(r: Result<()>, fallback: impl FnOnce() -> Result<()>) -> Result<()> {
    match r {
        Err(Error::Unsupported(_)) => fallback(),
        other => other,
    }
}

impl Rtx5090Kernels {
    /// A part `linears` quantizes through the one shared FP8 pass at prefill widths
    /// (velox_5090_linears_a8): a whole destination of an FP8-row weight under FP8 row activations
    /// that no other path in `linears` takes.
    fn a8_shared_part(&self, p: &LinearPart<'_, CudaBuffer>, ld: usize, m: usize) -> bool {
        let w = &p.w;
        p.col == 0
            && w.rows == ld
            && w.format == WeightFormat::Fp8RowBf16
            && q8_format(w, m).is_none()
            && rs_shared(w, m).is_none()
            && ggml_mmvq(w, m).is_none()
            && !bf16_skinny(w, m)
            && matches!(self.linear_act(w, m), ActQuant::Fp8Row)
    }

    /// moe_route_experts_shared: whole (`phase` 0), up to the SwiGLU product (1) or from it (2).
    #[allow(clippy::too_many_arguments)]
    fn moe_route_shared_phase(
        &self,
        x: &CudaBuffer,
        logits: &CudaBuffer,
        ids: &mut CudaBuffer,
        weights: &mut CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        shared: &MoeSharedDown<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        route: MoeRouteShape,
        counts: Option<&mut CudaBuffer>,
        phase: i32,
        live: Option<&CudaBuffer>,
    ) -> Result<()> {
        let (rows, k) = (route.rows, route.k);
        let Some(act) = moe_verify(bank, rows) else {
            return Err(Error::Unsupported("moe_route_experts_shared bank".into()));
        };
        if route.experts != bank.experts {
            return Err(Error::Unsupported("moe_route_experts_shared experts".into()));
        }
        let (a4, divisor, down_divisor) = match (act, bank.down_quant(act)) {
            (ActQuant::Nvfp4 { divisor }, ActQuant::Nvfp4 { divisor: d }) => (1, divisor, d),
            _ => (0, 0.0, 0.0),
        };
        let d = &shared.down;
        // SAFETY: CudaBackend validated the routes (check::moe_route), the bank, the shared
        // operands and the extents (check::moe_experts, check::linear, check::row_gate) and
        // serves_moe_route_experts_shared the shapes; the scratch holds moe_scratch_len slots for
        // this row count. The kernel writes ids and weights (moe_route's outputs).
        status(
            unsafe {
                velox_5090_moe_verify_shared(
                    x.as_ptr(),
                    ids.as_mut_ptr(),
                    weights.as_mut_ptr(),
                    bank.records.as_ptr().cast(),
                    bank.slots.as_ptr().cast(),
                    bank.map.as_ptr(),
                    bank.record_bytes as i64,
                    bank.slot_bytes as i64,
                    bank.gate.offset as i64,
                    bank.up.offset as i64,
                    bank.down.offset as i64,
                    to_i32("width", bank.width())?,
                    to_i32("hidden", bank.hidden())?,
                    to_i32("rows", rows)?,
                    to_i32("k", k)?,
                    to_i32("experts", bank.experts)?,
                    a4,
                    divisor,
                    down_divisor,
                    d.buf.as_ptr().cast(),
                    d.parent_rows as i64,
                    d.row_begin as i64,
                    to_i32("shared k", d.k)?,
                    shared.mid.as_ptr(),
                    shared.gate.as_ptr(),
                    shared.shape.gate_offset as i64,
                    shared.shape.gate_stride as i64,
                    y.as_mut_ptr(),
                    scratch.as_mut_ptr(),
                    logits.as_ptr(),
                    to_i32("row_len", route.row_len)?,
                    counts.map_or(std::ptr::null_mut(), |c| c.as_mut_ptr()),
                    phase,
                    live.map_or(std::ptr::null(), |l| l.as_ptr()),
                )
            },
            "rtx5090 moe_route_experts_shared (verify)",
        )
    }

    /// The prefill hyper-connection pre-mix's first half (velox_5090_hc_lo_a8): write-back, norm,
    /// E4M3 codes and bf16 inject logits in one pass, then down from those codes into `lo` (before
    /// SiLU). `write_xn` false: `xn` receives the per-stream inverse norms `[rows, streams]` in place
    /// of the normalised rows. False when the shape is not served (nothing written): down must run
    /// under FP8 row activations and the inject rows (bf16) under bf16 ones, the rounding of the
    /// op sequence it replaces.
    #[allow(clippy::too_many_arguments)]
    fn hc_lo_prefill(
        &self,
        r: &mut CudaBuffer,
        norm: &CudaBuffer,
        down: &WeightView<'_, CudaBuffer>,
        inject: &mut Option<(&WeightView<'_, CudaBuffer>, &mut CudaBuffer)>,
        combine: Option<HcCombineIn<'_, CudaBuffer>>,
        xn: &mut CudaBuffer,
        lo: &mut CudaBuffer,
        shape: HcPreShape,
        write_xn: bool,
        rb: Option<(&mut CudaBuffer, i32)>,
    ) -> Result<bool> {
        let t = shape.rows;
        let inject_bf16 = inject.as_ref().is_none_or(|(w, _)| {
            w.format == WeightFormat::Bf16
                && bf16_skinny(w, t)
                && matches!(self.linear_act(w, t), ActQuant::Bf16)
        });
        if !(hc_prefill_on()
            && down.format == WeightFormat::Fp8RowBf16
            && matches!(self.linear_act(down, t), ActQuant::Fp8Row)
            && inject_bf16)
        {
            return Ok(false);
        }
        let (injw, irow0, irows, inj) = match inject.as_mut() {
            Some((w, inj)) => (
                w.buf.as_ptr().cast::<u8>(),
                w.row_begin as i64,
                to_i32("inject rows", w.rows)?,
                inj.as_mut_ptr(),
            ),
            None => (std::ptr::null(), 0, 0, std::ptr::null_mut()),
        };
        let (y, injp, ld, col) = match &combine {
            Some(c) => (
                c.y.as_ptr(),
                c.inject.as_ptr(),
                to_i32("inject_ld", c.inject_ld)?,
                to_i32("inject_col", c.inject_col)?,
            ),
            None => (std::ptr::null(), std::ptr::null(), 0, 0),
        };
        let (rb_ptr, rmode) = match rb {
            Some((b, m)) => (b.as_mut_ptr().cast::<u16>(), m),
            None => (std::ptr::null_mut(), 0),
        };
        // SAFETY: extents validated by CudaBackend (check::hc_lo; xn holds rows * wide >= rows *
        // streams; rb rows * wide bf16 when given); VELOX_ERR_UNSUPPORTED returns before anything
        // is written.
        let code = unsafe {
            velox_5090_hc_lo_a8(
                r.as_mut_ptr(),
                norm.as_ptr(),
                y,
                injp,
                ld,
                col,
                down.buf.as_ptr().cast(),
                down.parent_rows as i64,
                down.row_begin as i64,
                to_i32("down rows", down.rows)?,
                injw,
                irow0,
                irows,
                xn.as_mut_ptr(),
                lo.as_mut_ptr(),
                inj,
                to_i32("rows", t)?,
                to_i32("streams", shape.streams)?,
                to_i32("dim", shape.dim)?,
                shape.eps,
                i32::from(write_xn),
                rb_ptr,
                rmode,
            )
        };
        match status(code, "rtx5090 hc_lo a8") {
            Err(Error::Unsupported(_)) => Ok(false),
            Ok(()) => Ok(true),
            Err(e) => Err(e),
        }
    }

    /// The whole pre-mix of a verify window with f16 or FP8 activations (velox_5090_hc_premix_a8v), as
    /// `VELOX_HC_ACT` asks and where the artifact allows them on both projections. `xn` is scratch.
    /// False: not served, nothing written.
    #[allow(clippy::too_many_arguments)]
    fn hc_premix_verify_a8(
        &self,
        r: &mut CudaBuffer,
        norm: &CudaBuffer,
        down: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        inject: &mut Option<(&WeightView<'_, CudaBuffer>, &mut CudaBuffer)>,
        combine: &Option<HcCombineIn<'_, CudaBuffer>>,
        xn: &mut CudaBuffer,
        h: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<bool> {
        let a8 = |w: &WeightView<'_, CudaBuffer>| {
            w.format == WeightFormat::Fp8RowBf16
                && matches!(w.act, ActPolicy::AllowA8 | ActPolicy::AllowA4 { .. })
        };
        let act = hc_verify_act();
        if !(act != HcVerifyAct::Exact
            && (2..=32).contains(&shape.rows)
            && a8(down)
            && a8(up)
            && inject.as_ref().is_none_or(|(w, _)| w.format == WeightFormat::Bf16))
        {
            return Ok(false);
        }
        let (injw, irow0, irows, inj) = match inject.as_mut() {
            Some((w, inj)) => (
                w.buf.as_ptr().cast::<u8>(),
                w.row_begin as i64,
                to_i32("inject rows", w.rows)?,
                inj.as_mut_ptr(),
            ),
            None => (std::ptr::null(), 0, 0, std::ptr::null_mut()),
        };
        let (y, injp, ld, col) = match combine {
            Some(c) => (
                c.y.as_ptr(),
                c.inject.as_ptr(),
                to_i32("inject_ld", c.inject_ld)?,
                to_i32("inject_col", c.inject_col)?,
            ),
            None => (std::ptr::null(), std::ptr::null(), 0, 0),
        };
        // SAFETY: extents validated by CudaBackend (check::hc_lo, check::hc_mix_up; xn holds
        // rows * wide >= rows * streams); VELOX_ERR_UNSUPPORTED returns before anything is written.
        let code = unsafe {
            velox_5090_hc_premix_a8v(
                r.as_mut_ptr(),
                norm.as_ptr(),
                down.buf.as_ptr().cast(),
                down.parent_rows as i64,
                down.row_begin as i64,
                to_i32("down rows", down.rows)?,
                up.buf.as_ptr().cast(),
                up.parent_rows as i64,
                up.row_begin as i64,
                to_i32("rank", up.k)?,
                injw,
                irow0,
                irows,
                y,
                injp,
                ld,
                col,
                xn.as_mut_ptr(),
                inj,
                h.as_mut_ptr(),
                to_i32("rows", shape.rows)?,
                to_i32("streams", shape.streams)?,
                to_i32("dim", shape.dim)?,
                shape.eps,
                i32::from(act == HcVerifyAct::Fp8),
            )
        };
        match status(code, "rtx5090 hc_premix a8 (verify)") {
            Err(Error::Unsupported(_)) => Ok(false),
            Ok(()) => Ok(true),
            Err(e) => Err(e),
        }
    }

    /// velox_5090_hc_mix_up_a8's shape screen: FP8 row-scaled up under FP8 row activations, 4
    /// streams, rank 256 (the kernel's own checks, so a refusal after hc_lo_prefill cannot happen).
    fn hc_mix_prefill_ok(&self, up: &WeightView<'_, CudaBuffer>, shape: HcPreShape) -> bool {
        hc_prefill_on()
            && up.format == WeightFormat::Fp8RowBf16
            && matches!(self.linear_act(up, shape.rows), ActQuant::Fp8Row)
            && shape.streams == 4
            && up.k == 256
            && shape.dim % 32 == 0
            && shape.rows > 64
    }
}

impl CudaKernels for Rtx5090Kernels {
    fn dspine2(&self, op: &mut Dsp2Op<'_, CudaBuffer>) -> Result<()> {
        match op {
            Dsp2Op::TailWalk { .. } => self.dspine2_tail_walk(op),
            _ => Err(Error::Unsupported("dspine2: portable".into())),
        }
    }

    fn native_ops(&self) -> &'static [Op] {
        &[
            Op::MatMul,
            Op::Linear,
            Op::Attention,
            Op::AttentionFull,
            Op::LinearSwiglu,
            Op::MoeExperts,
            Op::VitLayers,
            Op::VitLayersRope,
        ]
    }

    // Shapes were validated by CudaBackend before these are called.
    fn matmul(
        &self,
        x: &CudaBuffer,
        w: &CudaBuffer,
        y: &mut CudaBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let (mi, ni, ki) = (to_i32("m", m)?, to_i32("n", n)?, to_i32("k", k)?);
        let launch = if m <= SMALL_M_MAX {
            velox_5090_matmul_small_m
        } else {
            velox_5090_matmul_tiled
        };
        // SAFETY: extents validated by CudaBackend; kernels guard their own edges.
        let r = status(
            unsafe { launch(x.as_ptr(), w.as_ptr(), y.as_mut_ptr(), mi, ni, ki) },
            "rtx5090 matmul",
        );
        or_fallback(r, || portable::matmul(x, w, y, m, n, k))
    }

    fn moe_stages(&self) -> bool {
        true
    }

    fn moe_scratch_len(&self, bank: &ExpertBank<'_, CudaBuffer>, rows: usize, k: usize) -> usize {
        let portable = portable::moe_scratch_len(bank, rows, k);
        if let Some(act) = moe_verify(bank, rows) {
            if k > MOE_VERIFY_MAX_K {
                return portable; // moe_experts runs the portable kernel (see there)
            }
            // SAFETY: a pure size computation.
            let bytes = unsafe {
                velox_5090_moe_verify_scratch(
                    rows as i32,
                    k as i32,
                    bank.width() as i32,
                    bank.hidden() as i32,
                    bank.experts as i32,
                    matches!(act, ActQuant::Nvfp4 { .. }) as i32,
                )
            };
            return portable.max((bytes as usize).div_ceil(4));
        }
        if moe_prefill(bank, rows).is_some() && k <= MOE_PREFILL_MAX_K {
            // SAFETY: a pure size computation.
            let bytes = unsafe {
                velox_5090_moe_prefill_scratch(
                    rows as i32,
                    k as i32,
                    bank.width() as i32,
                    bank.hidden() as i32,
                    bank.experts as i32,
                )
            };
            // Native only: moe_experts refuses rather than run the portable kernel (pairs x
            // (width + hidden) f32, 320 MiB at 4096 rows) when this kernel declines at run time.
            if bytes > 0 {
                return (bytes as usize).div_ceil(4);
            }
            return portable;
        }
        if moe_nvfp4(bank, rows) {
            // SAFETY: a pure size computation.
            let bytes = unsafe {
                velox_5060_moe_nvfp4_scratch(
                    rows as i32,
                    k as i32,
                    bank.width() as i32,
                    bank.hidden() as i32,
                    bank.experts as i32,
                    moe_nvfp4_mode(rows),
                )
            };
            return portable.max((bytes as usize).div_ceil(4));
        }
        if moe_types(bank, rows).is_none() {
            return portable;
        }
        let (r, kk, w, h) = (
            rows as i32,
            k as i32,
            bank.width() as i32,
            bank.hidden() as i32,
        );
        // SAFETY: pure size computations.
        let bytes = unsafe {
            if rows <= MOE_DECODE_MAX {
                velox_5060_moe_scratch(r, kk, w, h)
            } else {
                velox_5060_moe_grouped_scratch(
                    r,
                    kk,
                    w,
                    h,
                    bank.experts as i32,
                    i32::from(moe_g256(bank, rows)),
                )
            }
        };
        portable.max((bytes as usize).div_ceil(4))
    }

    fn serves_moe_experts_shared(
        &self,
        bank: &ExpertBank<'_, CudaBuffer>,
        shared: &MoeSharedDown<'_, CudaBuffer>,
        rows: usize,
        k: usize,
    ) -> bool {
        moe_shared(self.linear_act(&shared.down, rows), bank, shared, rows, k)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_experts_shared(
        &self,
        x: &CudaBuffer,
        ids: &CudaBuffer,
        weights: &CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        shared: &MoeSharedDown<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        let Some(act) = moe_verify(bank, rows) else {
            return Err(Error::Unsupported("moe_experts_shared bank".into()));
        };
        let (a4, divisor, down_divisor) = match (act, bank.down_quant(act)) {
            (ActQuant::Nvfp4 { divisor }, ActQuant::Nvfp4 { divisor: d }) => (1, divisor, d),
            _ => (0, 0.0, 0.0),
        };
        let d = &shared.down;
        // SAFETY: CudaBackend validated the bank, the shared operands and the extents
        // (check::moe_experts, check::linear, check::row_gate) and serves_moe_experts_shared the
        // shapes; the scratch holds moe_scratch_len slots for this row count.
        status(
            unsafe {
                velox_5090_moe_verify_shared(
                    x.as_ptr(),
                    ids.as_ptr(),
                    weights.as_ptr(),
                    bank.records.as_ptr().cast(),
                    bank.slots.as_ptr().cast(),
                    bank.map.as_ptr(),
                    bank.record_bytes as i64,
                    bank.slot_bytes as i64,
                    bank.gate.offset as i64,
                    bank.up.offset as i64,
                    bank.down.offset as i64,
                    to_i32("width", bank.width())?,
                    to_i32("hidden", bank.hidden())?,
                    to_i32("rows", rows)?,
                    to_i32("k", k)?,
                    to_i32("experts", bank.experts)?,
                    a4,
                    divisor,
                    down_divisor,
                    d.buf.as_ptr().cast(),
                    d.parent_rows as i64,
                    d.row_begin as i64,
                    to_i32("shared k", d.k)?,
                    shared.mid.as_ptr(),
                    shared.gate.as_ptr(),
                    shared.shape.gate_offset as i64,
                    shared.shape.gate_stride as i64,
                    y.as_mut_ptr(),
                    scratch.as_mut_ptr(),
                    std::ptr::null(),
                    0,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                )
            },
            "rtx5090 moe_experts_shared (verify)",
        )
    }

    fn serves_moe_route_experts_shared(
        &self,
        bank: &ExpertBank<'_, CudaBuffer>,
        shared: &MoeSharedDown<'_, CudaBuffer>,
        route: MoeRouteShape,
    ) -> bool {
        moe_route_fused(route) && self.serves_moe_experts_shared(bank, shared, route.rows, route.k)
    }

    fn serves_moe_add(
        &self,
        bank: &ExpertBank<'_, CudaBuffer>,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        down: &WeightView<'_, CudaBuffer>,
        rows: usize,
        k: usize,
    ) -> bool {
        // The routed experts on the NVFP4 prefill kernel, the shared expert's gate | up on the FP8
        // SwiGLU GEMM (swiglu_down does not fuse FP8, so the model's composition is what it runs)
        // and its down on the FP8 GEMM, whose epilogue takes the gate.
        moe_verify(bank, rows).is_none()
            && moe_prefill(bank, rows).is_some()
            && k <= MOE_PREFILL_MAX_K
            && self.linear_swiglu_act(gate, up, rows) == Some(ActQuant::Fp8Row)
            && row_gate_a8(self.linear_act(down, rows), down, rows)
    }

    fn linear_row_gate(
        &self,
        x: &CudaBuffer,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        m: usize,
        gate: &CudaBuffer,
        shape: RowGateShape,
    ) -> Result<()> {
        if !row_gate_a8(self.linear_act(w, m), w, m) {
            return Err(Error::Unsupported("linear_row_gate".into()));
        }
        // SAFETY: CudaBackend validated x, w, y (check::linear) and the gate (check::row_gate);
        // velox_5090_linear_a8_gate refuses (VELOX_ERR_UNSUPPORTED) before writing y.
        status(
            unsafe {
                velox_5090_linear_a8_gate(
                    x.as_ptr(),
                    to_i32("m", m)?,
                    w.buf.as_ptr().cast(),
                    w.parent_rows as i64,
                    w.k as i64,
                    w.row_begin as i64,
                    to_i32("rows", w.rows)?,
                    y.as_mut_ptr(),
                    gate.as_ptr(),
                    shape.gate_offset as i64,
                    shape.gate_stride as i64,
                )
            },
            "rtx5090 linear a8 row gate",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_experts_add(
        &self,
        x: &CudaBuffer,
        ids: &CudaBuffer,
        weights: &CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        let Some((divisor, down_divisor)) = moe_prefill(bank, rows)
            .filter(|_| moe_verify(bank, rows).is_none() && k <= MOE_PREFILL_MAX_K)
        else {
            return Err(Error::Unsupported("moe_experts_add".into()));
        };
        // SAFETY: as moe_experts' prefill call. A refusal (VELOX_ERR_UNSUPPORTED) comes before
        // anything is added into y, so CudaBackend's composition may follow it.
        status(
            unsafe {
                velox_5090_moe_prefill(
                    x.as_ptr(),
                    ids.as_ptr(),
                    weights.as_ptr(),
                    bank.records.as_ptr().cast(),
                    bank.slots.as_ptr().cast(),
                    bank.map.as_ptr(),
                    bank.record_bytes as i64,
                    bank.slot_bytes as i64,
                    to_i32("slot_count", bank.slot_count)?,
                    bank.gate.offset as i64,
                    bank.up.offset as i64,
                    bank.down.offset as i64,
                    to_i32("width", bank.width())?,
                    to_i32("hidden", bank.hidden())?,
                    to_i32("rows", rows)?,
                    to_i32("k", k)?,
                    to_i32("experts", bank.experts)?,
                    divisor,
                    down_divisor,
                    y.as_mut_ptr(),
                    scratch.as_mut_ptr(),
                    1,
                )
            },
            "rtx5090 moe_experts_add (prefill)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route_experts_shared(
        &self,
        x: &CudaBuffer,
        logits: &CudaBuffer,
        ids: &mut CudaBuffer,
        weights: &mut CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        shared: &MoeSharedDown<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        route: MoeRouteShape,
        counts: Option<&mut CudaBuffer>,
    ) -> Result<()> {
        self.moe_route_shared_phase(x, logits, ids, weights, bank, shared, y, scratch, route, counts, 0, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route_experts_shared_begin(
        &self,
        x: &CudaBuffer,
        logits: &CudaBuffer,
        ids: &mut CudaBuffer,
        weights: &mut CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        shared: &MoeSharedDown<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        route: MoeRouteShape,
        counts: Option<&mut CudaBuffer>,
        live: Option<&CudaBuffer>,
    ) -> Result<bool> {
        self.moe_route_shared_phase(x, logits, ids, weights, bank, shared, y, scratch, route, counts, 1, live)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route_experts_shared_finish(
        &self,
        x: &CudaBuffer,
        logits: &CudaBuffer,
        ids: &mut CudaBuffer,
        weights: &mut CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        shared: &MoeSharedDown<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        route: MoeRouteShape,
    ) -> Result<()> {
        self.moe_route_shared_phase(x, logits, ids, weights, bank, shared, y, scratch, route, None, 2, None)
    }

    fn moe_experts_act(&self, bank: &ExpertBank<'_, CudaBuffer>, rows: usize) -> ActQuant {
        if moe_g256(bank, rows) {
            ActQuant::Int8G256
        } else if moe_types(bank, rows).is_some() {
            ActQuant::Int8G32
        } else if let Some(act) = moe_verify(bank, rows) {
            act
        } else if let Some((divisor, _)) = moe_prefill(bank, rows) {
            ActQuant::Nvfp4 { divisor }
        } else if moe_nvfp4(bank, rows) && moe_nvfp4_mode(rows) >= 2 {
            ActQuant::Bf16
        } else {
            ActQuant::Exact
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_experts(
        &self,
        x: &CudaBuffer,
        ids: &CudaBuffer,
        weights: &CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        if let Some(act) = moe_verify(bank, rows) {
            if k > MOE_VERIFY_MAX_K {
                // Past the kernel's route slots: the exact portable kernel, no coarser than the
                // rounding moe_experts_act reports.
                return portable::moe_experts(x, ids, weights, bank, y, scratch, rows, k);
            }
            let (a4, divisor, down_divisor) = match (act, bank.down_quant(act)) {
                (ActQuant::Nvfp4 { divisor }, ActQuant::Nvfp4 { divisor: d }) => (1, divisor, d),
                _ => (0, 0.0, 0.0),
            };
            // SAFETY: CudaBackend validated the bank and extents (check::moe_experts); the scratch
            // holds moe_scratch_len slots for this row count; expert ids past the bank are skipped.
            let r = status(
                unsafe {
                    velox_5090_moe_verify(
                        x.as_ptr(),
                        ids.as_ptr(),
                        weights.as_ptr(),
                        bank.records.as_ptr().cast(),
                        bank.slots.as_ptr().cast(),
                        bank.map.as_ptr(),
                        bank.record_bytes as i64,
                        bank.slot_bytes as i64,
                        bank.gate.offset as i64,
                        bank.up.offset as i64,
                        bank.down.offset as i64,
                        to_i32("width", bank.width())?,
                        to_i32("hidden", bank.hidden())?,
                        to_i32("rows", rows)?,
                        to_i32("k", k)?,
                        to_i32("experts", bank.experts)?,
                        a4,
                        divisor,
                        down_divisor,
                        y.as_mut_ptr(),
                        scratch.as_mut_ptr(),
                    )
                },
                "rtx5090 moe_experts (verify)",
            );
            return or_fallback(r, || {
                portable::moe_experts(x, ids, weights, bank, y, scratch, rows, k)
            });
        }
        if let Some((divisor, down_divisor)) = moe_prefill(bank, rows) {
            if k > MOE_PREFILL_MAX_K {
                // Past the kernel's route slots: the exact portable kernel, no coarser than the
                // rounding moe_experts_act reports.
                return portable::moe_experts(x, ids, weights, bank, y, scratch, rows, k);
            }
            // SAFETY: CudaBackend validated the bank and extents (check::moe_experts); the scratch
            // holds moe_scratch_len slots for this row count; expert ids past the bank are skipped;
            // moe_prefill checked that the records are device memory.
            let r = status(
                unsafe {
                    velox_5090_moe_prefill(
                        x.as_ptr(),
                        ids.as_ptr(),
                        weights.as_ptr(),
                        bank.records.as_ptr().cast(),
                        bank.slots.as_ptr().cast(),
                        bank.map.as_ptr(),
                        bank.record_bytes as i64,
                        bank.slot_bytes as i64,
                        to_i32("slot_count", bank.slot_count)?,
                        bank.gate.offset as i64,
                        bank.up.offset as i64,
                        bank.down.offset as i64,
                        to_i32("width", bank.width())?,
                        to_i32("hidden", bank.hidden())?,
                        to_i32("rows", rows)?,
                        to_i32("k", k)?,
                        to_i32("experts", bank.experts)?,
                        divisor,
                        down_divisor,
                        y.as_mut_ptr(),
                        scratch.as_mut_ptr(),
                        0,
                    )
                },
                "rtx5090 moe_experts (prefill)",
            );
            // moe_scratch_len sized the scratch for this kernel only: the portable kernel would
            // overrun a smaller buffer, so decline loudly instead.
            return or_fallback(r, || {
                let need = portable::moe_scratch_len(bank, rows, k);
                if scratch.len() < need {
                    return Err(Error::Backend(format!(
                        "rtx5090 moe prefill declined; portable needs {need} scratch slots, have {}",
                        scratch.len()
                    )));
                }
                portable::moe_experts(x, ids, weights, bank, y, scratch, rows, k)
            });
        }
        if moe_nvfp4(bank, rows) {
            // SAFETY: CudaBackend validated the bank and extents (check::moe_experts); the scratch
            // holds moe_scratch_len slots for this row count; expert ids past the bank are skipped.
            let r = status(
                unsafe {
                    velox_5060_moe_nvfp4(
                        x.as_ptr(),
                        ids.as_ptr(),
                        weights.as_ptr(),
                        bank.records.as_ptr().cast(),
                        bank.slots.as_ptr().cast(),
                        bank.map.as_ptr(),
                        bank.record_bytes as i64,
                        bank.slot_bytes as i64,
                        bank.gate.offset as i64,
                        bank.up.offset as i64,
                        bank.down.offset as i64,
                        to_i32("width", bank.width())?,
                        to_i32("hidden", bank.hidden())?,
                        to_i32("rows", rows)?,
                        to_i32("k", k)?,
                        to_i32("experts", bank.experts)?,
                        moe_nvfp4_mode(rows),
                        y.as_mut_ptr(),
                        scratch.as_mut_ptr(),
                    )
                },
                "rtx5060 moe_experts (nvfp4)",
            );
            return or_fallback(r, || {
                portable::moe_experts(x, ids, weights, bank, y, scratch, rows, k)
            });
        }
        let Some((tu, td)) = moe_types(bank, rows) else {
            return portable::moe_experts(x, ids, weights, bank, y, scratch, rows, k);
        };
        // SAFETY: CudaBackend validated the bank and extents (check::moe_experts); the scratch
        // holds moe_scratch_len slots; expert ids come from moe_route.
        if rows > MOE_DECODE_MAX {
            // SAFETY: as below; the scratch holds moe_scratch_len slots for this row count.
            let r = status(
                unsafe {
                    velox_5060_moe_grouped(
                        x.as_ptr(),
                        ids.as_ptr(),
                        weights.as_ptr(),
                        bank.records.as_ptr().cast(),
                        bank.slots.as_ptr().cast(),
                        bank.map.as_ptr(),
                        bank.record_bytes as i64,
                        bank.slot_bytes as i64,
                        tu,
                        bank.gate.offset as i64,
                        bank.up.offset as i64,
                        td,
                        bank.down.offset as i64,
                        to_i32("width", bank.width())?,
                        to_i32("hidden", bank.hidden())?,
                        to_i32("rows", rows)?,
                        k as i32,
                        to_i32("experts", bank.experts)?,
                        y.as_mut_ptr(),
                        scratch.as_mut_ptr(),
                        i32::from(moe_g256(bank, rows)),
                    )
                },
                "rtx5060 moe_experts (grouped)",
            );
            return or_fallback(r, || {
                portable::moe_experts(x, ids, weights, bank, y, scratch, rows, k)
            });
        }
        let r = status(
            unsafe {
                velox_5060_moe_experts(
                    x.as_ptr(),
                    ids.as_ptr(),
                    weights.as_ptr(),
                    bank.records.as_ptr().cast(),
                    bank.slots.as_ptr().cast(),
                    bank.map.as_ptr(),
                    bank.record_bytes as i64,
                    bank.slot_bytes as i64,
                    tu,
                    bank.gate.offset as i64,
                    bank.up.offset as i64,
                    td,
                    bank.down.offset as i64,
                    to_i32("width", bank.width())?,
                    to_i32("hidden", bank.hidden())?,
                    rows as i32,
                    k as i32,
                    y.as_mut_ptr(),
                    scratch.as_mut_ptr(),
                )
            },
            "rtx5060 moe_experts",
        );
        or_fallback(r, || {
            portable::moe_experts(x, ids, weights, bank, y, scratch, rows, k)
        })
    }

    /// Only the f32-cache flash prefill kernel takes its position by value; the NVFP4 verify
    /// kernel and the portable paths stage theirs.
    fn attention_replays(&self, s: AttnShape) -> bool {
        verify_nvfp4(&s) || self.attention_precision(s) == AttnPrecision::Exact
    }

    fn attention_precision(&self, s: AttnShape) -> AttnPrecision {
        if verify_nvfp4(&s) {
            return AttnPrecision::F16;
        }
        // The flash kernel reads f32 caches; other packed caches take the portable KV path.
        if s.kv == KvFormat::F32
            && s.tokens >= FLASH_MIN_TOKENS
            && s.head_dim == 256
            && s.heads % s.kv_heads == 0
            && s.kv_len() <= i32::MAX as usize
        {
            if fp8_pv(&s) {
                AttnPrecision::Fp8QkFp8Pv
            } else {
                AttnPrecision::Fp8QkF16Pv
            }
        } else {
            AttnPrecision::Exact
        }
    }

    /// [`velox_core::Backend::hc_lo`]: the tensor-core kernels (write-back folded in) for FP8-row
    /// down and bf16 inject rows at decode / verify widths; otherwise the portable path.
    fn hc_lo(
        &self,
        r: &mut CudaBuffer,
        norm: &CudaBuffer,
        down: &WeightView<'_, CudaBuffer>,
        mut inject: Option<(&WeightView<'_, CudaBuffer>, &mut CudaBuffer)>,
        combine: Option<HcCombineIn<'_, CudaBuffer>>,
        xn: &mut CudaBuffer,
        lo: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<()> {
        let inject_ok = inject
            .as_ref()
            .is_none_or(|(w, _)| w.format == WeightFormat::Bf16);
        if down.format == WeightFormat::Fp8RowBf16 && inject_ok {
            let (injw, irow0, irows, inj) = match inject.as_mut() {
                Some((w, inj)) => (
                    w.buf.as_ptr().cast::<u8>(),
                    w.row_begin as i64,
                    to_i32("inject rows", w.rows)?,
                    inj.as_mut_ptr(),
                ),
                None => (std::ptr::null(), 0, 0, std::ptr::null_mut()),
            };
            let (y, injp, ld, col) = match combine {
                Some(c) => (
                    c.y.as_ptr(),
                    c.inject.as_ptr(),
                    to_i32("inject_ld", c.inject_ld)?,
                    to_i32("inject_col", c.inject_col)?,
                ),
                None => (std::ptr::null(), std::ptr::null(), 0, 0),
            };
            // SAFETY: extents validated by CudaBackend (check::hc_lo); the kernel reads the
            // weight views' rows only.
            let code = unsafe {
                velox_5090_hc_lo(
                    r.as_mut_ptr(),
                    norm.as_ptr(),
                    down.buf.as_ptr().cast(),
                    down.parent_rows as i64,
                    down.row_begin as i64,
                    to_i32("down rows", down.rows)?,
                    injw,
                    irow0,
                    irows,
                    y,
                    injp,
                    ld,
                    col,
                    xn.as_mut_ptr(),
                    lo.as_mut_ptr(),
                    inj,
                    to_i32("rows", shape.rows)?,
                    to_i32("streams", shape.streams)?,
                    to_i32("dim", shape.dim)?,
                    shape.eps,
                )
            };
            match status(code, "rtx5090 hc_lo") {
                Err(Error::Unsupported(_)) => {}
                other => return other,
            }
        }
        // Prefill widths: one pass for the write-back, norm, FP8 codes and inject logits
        // (velox_5090_hc_lo_a8), with the rounding the four-kernel path below has.
        if self.hc_lo_prefill(r, norm, down, &mut inject, combine, xn, lo, shape, true, None)? {
            return portable::silu(lo, shape.rows * down.rows);
        }
        if let Some(c) = combine {
            portable::hc_combine(r, c.y, c.inject, c.shape(&shape))?;
        }
        let fused_inject = inject.as_mut().map(|(w, inj)| (*w, &mut **inj));
        if portable::hc_lo(r, norm, down, fused_inject, xn, lo, shape)? {
            return Ok(());
        }
        let t = shape.rows;
        portable::rms_norm_groups(r, norm, xn, t, shape.streams, shape.dim, shape.eps)?;
        // Prefill widths: this branch's GEMMs under the weight's activation policy (the portable
        // tiled kernel took 35% of a 2048-token Qwen4 chunk).
        self.linear(xn, down, lo, t)?;
        portable::silu(lo, t * down.rows)?;
        if let Some((w, inj)) = inject {
            self.linear(xn, w, inj, t)?;
        }
        Ok(())
    }

    /// [`velox_core::Backend::rms_norm_sigmoid_gated_linear`]: at prefill widths, with the projection
    /// under FP8 row activations and 128-wide heads, the gated rows go straight to its E4M3 input
    /// (velox_5090_gated_linear_a8, bit-identical); otherwise the two ops.
    #[allow(clippy::too_many_arguments)]
    fn gdn_bf16(&self, tokens: usize) -> bool {
        gdn_bf16_on() && hc_prefill_on() && tokens > A8_SHARED_MIN_M
    }

    /// The bf16 GDN prefill path's projections: every destination one whole FP8-row part of one
    /// K, through velox_5090_linears_a8_mask (one quantization of x). Anything else: Unsupported.
    fn linears_bf16(
        &self,
        x: &CudaBuffer,
        dsts: &mut [LinearDst<'_, '_, '_, CudaBuffer>],
        bf16: u32,
        m: usize,
    ) -> Result<()> {
        if m <= A8_SHARED_MIN_M || dsts.is_empty() || dsts.len() > 8 {
            return Err(Error::Unsupported("linears_bf16 shape".into()));
        }
        let mut parts: Vec<VeloxA4Part> = Vec::with_capacity(dsts.len());
        let mut k = None;
        for d in dsts.iter_mut() {
            let ld = d.ld;
            let [p] = d.parts else {
                return Err(Error::Unsupported(
                    "linears_bf16: one part per destination".into(),
                ));
            };
            let w = &p.w;
            if p.col != 0
                || w.rows != ld
                || w.format != WeightFormat::Fp8RowBf16
                || !matches!(self.linear_act(w, m), ActQuant::Fp8Row)
                || *k.get_or_insert(w.k) != w.k
            {
                return Err(Error::Unsupported(
                    "linears_bf16: FP8-row whole parts of one K".into(),
                ));
            }
            parts.push(VeloxA4Part {
                w: w.buf.as_ptr().cast::<u8>(),
                parent_rows: w.parent_rows as i64,
                row_begin: w.row_begin as i64,
                rows: to_i32("rows", w.rows)?,
                input_divisor: 0.0,
                y: d.y.as_mut_ptr(),
            });
        }
        let k = k.expect("one part at least");
        // SAFETY: CudaBackend::linears_bf16 checked every part's view and destination (bf16
        // destinations at two values per slot); x holds m rows of K.
        status(
            unsafe {
                velox_5090_linears_a8_mask(
                    x.as_ptr(),
                    to_i32("m", m)?,
                    k as i64,
                    parts.len() as i32,
                    parts.as_ptr(),
                    bf16,
                )
            },
            "rtx5090 linears a8 bf16",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn conv1d_silu_gated_delta_net_bf16(
        &self,
        x16: &CudaBuffer,
        conv_weight: &CudaBuffer,
        conv_state: &mut CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state: &mut CudaBuffer,
        out16: &mut CudaBuffer,
        conv: velox_core::backend::ConvShape,
        s: velox_core::backend::GdnShape,
    ) -> Result<()> {
        if s.tokens == 0
            || s.k_dim != 128
            || conv.width != 4
            || conv.channels != s.qkv_width()
            || conv.tokens != s.tokens
            || conv.row0 != s.row0
            || s.row0 * s.qkv_width() % 2 != 0
        {
            return Err(Error::Unsupported("gdn bf16 shape".into()));
        }
        // SAFETY: CudaBackend validated the extents (check::conv1d, check::gdn over the doubled
        // bf16 extents); the bf16 rows start at row0 of the packed layouts.
        let code = unsafe {
            velox_5060_gdn_chunk_conv_bf16(
                x16.as_ptr().cast::<u16>().add(s.row0 * s.qkv_width()),
                conv_weight.as_ptr(),
                conv_state.as_mut_ptr(),
                ab.as_ptr().add(s.row0 * 2 * s.v_heads),
                a_log.as_ptr(),
                dt_bias.as_ptr(),
                state.as_mut_ptr(),
                out16
                    .as_mut_ptr()
                    .cast::<u16>()
                    .add(s.row0 * s.v_heads * s.v_dim),
                to_i32("tokens", s.tokens)?,
                to_i32("k_heads", s.k_heads)?,
                to_i32("v_heads", s.v_heads)?,
                to_i32("k_dim", s.k_dim)?,
                to_i32("v_dim", s.v_dim)?,
            )
        };
        status(code, "rtx5060 gdn chunk conv bf16")
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_sigmoid_gated_linear_bf16(
        &self,
        x16: &CudaBuffer,
        weight: &CudaBuffer,
        gate16: &CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        tokens: usize,
    ) -> Result<()> {
        if dim != 128
            || tokens == 0
            || rows % tokens != 0
            || (rows / tokens) * dim != w.k
            || w.format != WeightFormat::Fp8RowBf16
            || !matches!(self.linear_act(w, tokens), ActQuant::Fp8Row)
        {
            return Err(Error::Unsupported("gated linear bf16 shape".into()));
        }
        let offset = if matches!(kind, NormKind::Plain) {
            0.0
        } else {
            1.0
        };
        // SAFETY: extents validated by CudaBackend (check::rms_norm over the doubled bf16 extents,
        // check::linear).
        let code = unsafe {
            velox_5090_gated_linear_a8_bf16(
                x16.as_ptr().cast::<u16>(),
                weight.as_ptr(),
                gate16.as_ptr().cast::<u16>(),
                to_i32("tokens", tokens)?,
                to_i32("heads", rows / tokens)?,
                eps,
                offset,
                w.buf.as_ptr().cast(),
                w.parent_rows as i64,
                w.row_begin as i64,
                to_i32("rows", w.rows)?,
                y.as_mut_ptr(),
            )
        };
        status(code, "rtx5090 gated linear a8 bf16")
    }

    fn rms_norm_sigmoid_gated_linear(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        gate: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        tokens: usize,
    ) -> Result<()> {
        if hc_prefill_on()
            && dim == 128
            && tokens > 0
            && rows % tokens == 0
            && (rows / tokens) * dim == w.k
            && w.format == WeightFormat::Fp8RowBf16
            && matches!(self.linear_act(w, tokens), ActQuant::Fp8Row)
        {
            let offset = if matches!(kind, NormKind::Plain) { 0.0 } else { 1.0 };
            // SAFETY: extents validated by CudaBackend (check::rms_norm, check::linear).
            let code = unsafe {
                velox_5090_gated_linear_a8(
                    x.as_ptr(),
                    weight.as_ptr(),
                    gate.as_ptr(),
                    to_i32("tokens", tokens)?,
                    to_i32("heads", rows / tokens)?,
                    eps,
                    offset,
                    w.buf.as_ptr().cast(),
                    w.parent_rows as i64,
                    w.row_begin as i64,
                    to_i32("rows", w.rows)?,
                    y.as_mut_ptr(),
                )
            };
            match status(code, "rtx5090 gated linear a8") {
                Err(Error::Unsupported(_)) => {}
                other => return other,
            }
        }
        // While a graph is recorded: the same kernel, launched so that the projection after it reads
        // its weights meanwhile (kernels/velox_early.cuh).
        let offset = i32::from(!matches!(kind, NormKind::Plain));
        // SAFETY: extents validated by CudaBackend (check::rms_norm, check::linear).
        let code = unsafe {
            velox_5090_norm_gate_early(
                x.as_ptr(),
                weight.as_ptr(),
                gate.as_mut_ptr(),
                to_i32("rows", rows)?,
                to_i32("dim", dim)?,
                eps,
                offset,
            )
        };
        match status(code, "rtx5090 norm gate") {
            Err(Error::Unsupported(_)) => {
                self.rms_norm_sigmoid_gated(x, weight, gate, rows, dim, eps, kind)?;
            }
            other => other?,
        }
        self.linear(gate, w, y, tokens)
    }

    /// Verify widths in a graph step: the portable kernel's arithmetic, launched so that the kernels
    /// after it may start early (kernels/velox_early.cuh).
    fn conv1d_silu(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        state_in: Option<&CudaBuffer>,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
        s: velox_core::backend::ConvShape,
    ) -> Result<()> {
        if s.width != 4
            || !(1..=16).contains(&s.tokens)
            || velox_cuda::graph_mode() == velox_cuda::GraphMode::None
        {
            return portable::conv1d_silu(x, weight, state_in, state, out, s);
        }
        let si = state_in.map_or(state.as_ptr(), CudaBuffer::as_ptr);
        // Graph steps stage the states: a recording serves any session.
        let Some(pp) = portable::graph_params(&[si as i64, state.as_mut_ptr() as i64])? else {
            return Ok(());
        };
        // SAFETY: CudaBackend validated the buffers against `s` (check::conv1d).
        status(
            unsafe {
                velox_5090_conv1d_early(
                    x.as_ptr().add(s.row0 * s.channels),
                    weight.as_ptr(),
                    si,
                    state.as_mut_ptr(),
                    out.as_mut_ptr().add(s.row0 * s.channels),
                    to_i32("tokens", s.tokens)?,
                    to_i32("channels", s.channels)?,
                    to_i32("width", s.width)?,
                    pp,
                )
            },
            "rtx5090 conv1d_silu",
        )
    }

    /// [`velox_core::Backend::sigmoid_mul_linear`]: at prefill widths the gate goes into the
    /// projection's quantization, so the gated rows never reach memory.
    fn sigmoid_mul_linear(
        &self,
        x: &mut CudaBuffer,
        gate: &CudaBuffer,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        tokens: usize,
    ) -> Result<()> {
        if w.k == 32 * 128
            && w.format == WeightFormat::Fp8RowBf16
            && matches!(self.linear_act(w, tokens), ActQuant::Fp8Row)
        {
            // SAFETY: extents validated by CudaBackend (check::linear); a null weight means no norm.
            let code = unsafe {
                velox_5090_gated_linear_a8(
                    x.as_ptr(),
                    std::ptr::null(),
                    gate.as_ptr(),
                    to_i32("tokens", tokens)?,
                    32,
                    0.0,
                    0.0,
                    w.buf.as_ptr().cast(),
                    w.parent_rows as i64,
                    w.row_begin as i64,
                    to_i32("rows", w.rows)?,
                    y.as_mut_ptr(),
                )
            };
            match status(code, "rtx5090 gated linear a8") {
                Err(Error::Unsupported(_)) => {}
                other => return other,
            }
        }
        self.sigmoid_mul(x, gate, tokens * w.k)?;
        self.linear(x, w, y, tokens)
    }

    /// [`velox_core::Backend::hc_premix`]: at prefill widths the normalised rows never reach memory
    /// (velox_5090_hc_lo_a8 leaves the inverse norms in `xn`, velox_5090_hc_mix_up_a8 forms the rows
    /// from `r` again, bit for bit, and applies lo's SiLU in its quantization); otherwise hc_lo then
    /// hc_mix_up.
    #[allow(clippy::too_many_arguments)]
    fn hc_premix(
        &self,
        r: &mut CudaBuffer,
        norm: &CudaBuffer,
        down: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        mut inject: Option<(&WeightView<'_, CudaBuffer>, &mut CudaBuffer)>,
        combine: Option<HcCombineIn<'_, CudaBuffer>>,
        xn: &mut CudaBuffer,
        lo: &mut CudaBuffer,
        gate: &mut CudaBuffer,
        h: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<()> {
        if self.hc_premix_verify_a8(r, norm, down, up, &mut inject, &combine, xn, h, shape)? {
            return Ok(());
        }
        if self.hc_mix_prefill_ok(up, shape)
            && self.hc_lo_prefill(r, norm, down, &mut inject, combine, xn, lo, shape, false, None)?
        {
            // SAFETY: extents validated by CudaBackend (check::hc_lo, check::hc_mix_up).
            let code = unsafe {
                velox_5090_hc_mix_up_a8(
                    r.as_ptr(),
                    lo.as_ptr(),
                    up.buf.as_ptr().cast(),
                    up.parent_rows as i64,
                    up.row_begin as i64,
                    to_i32("rank", up.k)?,
                    h.as_mut_ptr(),
                    to_i32("rows", shape.rows)?,
                    to_i32("streams", shape.streams)?,
                    to_i32("dim", shape.dim)?,
                    xn.as_ptr(),
                    norm.as_ptr(),
                    1,
                    0,
                )
            };
            // A refusal here would leave r written back: an error, not a fallback.
            return match status(code, "rtx5090 hc_mix_up a8 (from r)") {
                Err(Error::Unsupported(m)) => Err(Error::Backend(m)),
                other => other,
            };
        }
        self.hc_lo(r, norm, down, inject, combine, xn, lo, shape)?;
        self.hc_mix_up(xn, lo, up, gate, h, shape)
    }

    /// [`velox_core::Backend::serves_hc_bf16r`]: Qwen4's prefill widths (velox_5090_hc_lo_a8 and
    /// velox_5090_hc_mix_up_a8 on the bf16 store).
    fn serves_hc_bf16r(&self, shape: &HcPreShape) -> bool {
        hc_prefill_on()
            && shape.rows > 64
            && shape.streams == 4
            && shape.dim == 2048
            && i32::try_from(shape.rows).is_ok()
    }

    /// [`velox_core::Backend::hc_premix_bf16r`]: [`Self::hc_premix`]'s two kernels reading and
    /// writing the bf16 store (half the bytes of the f32 residual); otherwise the conversions
    /// around the f32 ops.
    #[allow(clippy::too_many_arguments)]
    fn hc_premix_bf16r(
        &self,
        rb: &mut CudaBuffer,
        r: &mut CudaBuffer,
        r_live: bool,
        norm: &CudaBuffer,
        down: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        mut inject: Option<(&WeightView<'_, CudaBuffer>, &mut CudaBuffer)>,
        combine: Option<HcCombineIn<'_, CudaBuffer>>,
        xn: &mut CudaBuffer,
        lo: &mut CudaBuffer,
        gate: &mut CudaBuffer,
        h: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<()> {
        let rmode = if r_live { 2 } else { 1 };
        if self.serves_hc_bf16r(&shape)
            && self.hc_mix_prefill_ok(up, shape)
            && self.hc_lo_prefill(
                r,
                norm,
                down,
                &mut inject,
                combine,
                xn,
                lo,
                shape,
                false,
                Some((&mut *rb, rmode)),
            )?
        {
            // SAFETY: extents validated by CudaBackend (check::hc_lo, check::hc_mix_up, rb's
            // bf16 extent).
            let code = unsafe {
                velox_5090_hc_mix_up_a8(
                    rb.as_ptr(),
                    lo.as_ptr(),
                    up.buf.as_ptr().cast(),
                    up.parent_rows as i64,
                    up.row_begin as i64,
                    to_i32("rank", up.k)?,
                    h.as_mut_ptr(),
                    to_i32("rows", shape.rows)?,
                    to_i32("streams", shape.streams)?,
                    to_i32("dim", shape.dim)?,
                    xn.as_ptr(),
                    norm.as_ptr(),
                    1,
                    1,
                )
            };
            // A refusal here would leave rb written: an error, not a fallback.
            return match status(code, "rtx5090 hc_mix_up a8 (from rb)") {
                Err(Error::Unsupported(m)) => Err(Error::Backend(m)),
                other => other,
            };
        }
        let n = shape.rows * shape.streams * shape.dim;
        if !r_live {
            self.bf16_to_f32(rb, r, n)?;
        }
        if let Some(c) = combine {
            self.hc_combine(r, c.y, c.inject, c.shape(&shape))?;
        }
        self.f32_to_bf16(r, rb, n)?;
        self.bf16_to_f32(rb, r, n)?;
        self.hc_premix(r, norm, down, up, inject, None, xn, lo, gate, h, shape)
    }

    /// [`velox_core::Backend::hc_mix_up`]: the tensor-core kernel for an FP8-row `up` at decode /
    /// verify widths (`gate` untouched); otherwise the portable path.
    fn hc_mix_up(
        &self,
        xn: &CudaBuffer,
        lo: &CudaBuffer,
        up: &WeightView<'_, CudaBuffer>,
        gate: &mut CudaBuffer,
        h: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<()> {
        if up.format == WeightFormat::Fp8RowBf16 {
            // SAFETY: extents validated by CudaBackend (check::hc_mix_up).
            let code = unsafe {
                velox_5090_hc_mix_up(
                    xn.as_ptr(),
                    lo.as_ptr(),
                    up.buf.as_ptr().cast(),
                    up.parent_rows as i64,
                    up.row_begin as i64,
                    to_i32("rank", up.k)?,
                    h.as_mut_ptr(),
                    to_i32("rows", shape.rows)?,
                    to_i32("streams", shape.streams)?,
                    to_i32("dim", shape.dim)?,
                )
            };
            match status(code, "rtx5090 hc_mix_up") {
                Err(Error::Unsupported(_)) => {}
                other => return other,
            }
        }
        // Prefill widths: the up projection and the mix in one kernel, gate kept in registers
        // (velox_5090_hc_mix_up_a8; the rounding of linear under FP8 row activations + hc_mix).
        if hc_prefill_on()
            && up.format == WeightFormat::Fp8RowBf16
            && matches!(self.linear_act(up, shape.rows), ActQuant::Fp8Row)
        {
            // SAFETY: extents validated by CudaBackend (check::hc_mix_up).
            let code = unsafe {
                velox_5090_hc_mix_up_a8(
                    xn.as_ptr(),
                    lo.as_ptr(),
                    up.buf.as_ptr().cast(),
                    up.parent_rows as i64,
                    up.row_begin as i64,
                    to_i32("rank", up.k)?,
                    h.as_mut_ptr(),
                    to_i32("rows", shape.rows)?,
                    to_i32("streams", shape.streams)?,
                    to_i32("dim", shape.dim)?,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    0,
                )
            };
            match status(code, "rtx5090 hc_mix_up a8") {
                Err(Error::Unsupported(_)) => {}
                other => return other,
            }
        }
        if portable::hc_mix_up(xn, lo, up, gate, h, shape)? {
            return Ok(());
        }
        self.linear(lo, up, gate, shape.rows)?;
        portable::hc_mix(xn, gate, h, shape.rows, shape.streams, shape.dim)
    }

    /// NVFP4 caches of Qwen4-35B-A3B's shape (2 KV heads of 256): rtx5090_qsa.cu's encoder, one
    /// warp per row (bit-exact with the portable kernel); every other shape and format (Qwen3.8-27B
    /// included) the portable kernel.
    fn kv_store(
        &self,
        k: &CudaBuffer,
        v: &CudaBuffer,
        k_cache: &mut CudaBuffer,
        v_cache: &mut CudaBuffer,
        s: KvStoreShape,
    ) -> Result<()> {
        if s.format != KvFormat::Nvfp4
            || s.head_dim != 256
            || s.kv_heads != 2
            || !kv_store_nvfp4_on()
        {
            return portable::kv_store(k, v, k_cache, v_cache, s);
        }
        velox_core::check::kv_store(k.len(), v.len(), k_cache.len(), v_cache.len(), &s)?;
        let Some(params) = portable::graph_params(&[
            s.pos0 as i64,
            k_cache.as_ptr() as i64,
            v_cache.as_ptr() as i64,
        ])?
        else {
            return Ok(());
        };
        // SAFETY: buffer extents validated above.
        status(
            unsafe {
                velox_5090_kv_store_nvfp4(
                    k.as_ptr(),
                    v.as_ptr(),
                    k_cache.as_mut_ptr().cast(),
                    v_cache.as_mut_ptr().cast(),
                    to_i32("tokens", s.tokens)?,
                    to_i32("kv_heads", s.kv_heads)?,
                    to_i32("head_dim", s.head_dim)?,
                    s.pos0 as i64,
                    velox_core::kv::hadamard_norm(s.head_dim),
                    params,
                )
            },
            "rtx5090 kv_store (nvfp4)",
        )
    }

    fn qsa_pool(
        &self,
        raw: Option<&CudaBuffer>,
        weight: &CudaBuffer,
        positions: Option<&CudaBuffer>,
        pooled: &mut CudaBuffer,
        s: QsaPoolShape,
    ) -> Result<()> {
        // rtx5090_qsa.cu: the portable bf16 kernel with its f64 pow per pair from a table.
        if !s.bf16 || s.dim > 1024 || s.rotary_dim / 2 > 512 {
            return portable::qsa_pool(raw, weight, positions, pooled, s);
        }
        // In place (`raw: None`, checked by CudaBackend): each thread reads its column of the
        // block's rows before writing that column of the block's last row.
        let raw_ptr = raw.map_or(pooled.as_ptr(), CudaBuffer::as_ptr);
        to_i32("pooled positions", (s.block0 + s.blocks) * s.ratio)?;
        let pos = positions.map_or(std::ptr::null(), CudaBuffer::as_ptr);
        // Graph steps stage what the portable kernel stages: the first block, the block count (0
        // included), the caches and the positions.
        let Some(params) = portable::graph_params(&[
            s.block0 as i64,
            raw_ptr as i64,
            pooled.as_ptr() as i64,
            s.pos_delta,
            pos as i64,
            s.blocks as i64,
        ])?
        else {
            return Ok(());
        };
        // SAFETY: extents validated by CudaBackend (check::qsa_pool).
        status(
            unsafe {
                velox_5090_qsa_pool(
                    raw_ptr,
                    weight.as_ptr(),
                    pos,
                    pooled.as_mut_ptr(),
                    s.block0 as i32,
                    to_i32("blocks", s.blocks)?,
                    to_i32("ratio", s.ratio)?,
                    to_i32("dim", s.dim)?,
                    to_i32("rotary_dim", s.rotary_dim)?,
                    s.theta,
                    s.eps,
                    s.raw_offset as i64,
                    s.raw_stride as i64,
                    s.pooled_offset as i64,
                    s.pooled_stride as i64,
                    i32::from(s.bf16),
                    s.pos_delta,
                    to_i32("axes", s.axes.max(1))?,
                    params,
                    i32::from(graph_mode() != GraphMode::None),
                )
            },
            "rtx5090 qsa_pool",
        )
    }

    fn qsa_select(
        &self,
        q: &CudaBuffer,
        pooled: &CudaBuffer,
        sel: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        s: QsaSelectShape,
    ) -> Result<()> {
        // Graph steps size the grids for the step's KV bucket and read the position (hence the
        // block count) from the staged values, as the portable kernels do.
        let grid_blocks = match graph_mode() {
            GraphMode::None => s.complete_blocks(s.tokens - 1),
            _ => portable::kv_grid(s.pos0 + s.tokens) / s.ratio,
        };
        if !qsa_verify(&s, grid_blocks) {
            if qsa_wide(&s) {
                to_i32("positions", s.pos0 + s.tokens)?;
                // SAFETY: extents validated by CudaBackend (check::qsa_select).
                let code = unsafe {
                    velox_5090_qsa_select_wide(
                        q.as_ptr(),
                        pooled.as_ptr(),
                        sel.as_mut_ptr(),
                        scratch.as_mut_ptr(),
                        to_i32("tokens", s.tokens)?,
                        to_i32("heads", s.heads)?,
                        to_i32("dim", s.dim)?,
                        s.pos0 as i32,
                        to_i32("ratio", s.ratio)?,
                        to_i32("budget", s.budget)?,
                        s.pooled_offset as i64,
                        s.pooled_stride as i64,
                    )
                };
                match status(code, "rtx5090 qsa_select_wide") {
                    // Refused before anything ran.
                    Err(Error::Unsupported(_)) => {}
                    r => return r,
                }
            }
            return portable::qsa_select(q, pooled, sel, scratch, s);
        }
        to_i32("positions", s.pos0 + s.tokens)?;
        let Some(params) = portable::graph_params(&[s.pos0 as i64, pooled.as_ptr() as i64])? else {
            return Ok(());
        };
        // SAFETY: extents validated by CudaBackend (check::qsa_select).
        status(
            unsafe {
                velox_5090_qsa_select(
                    q.as_ptr(),
                    pooled.as_ptr(),
                    sel.as_mut_ptr(),
                    scratch.as_mut_ptr(),
                    to_i32("tokens", s.tokens)?,
                    to_i32("heads", s.heads)?,
                    to_i32("dim", s.dim)?,
                    s.pos0 as i32,
                    to_i32("ratio", s.ratio)?,
                    to_i32("budget", s.budget)?,
                    s.pooled_offset as i64,
                    s.pooled_stride as i64,
                    i32::from(s.bf16),
                    to_i32("grid blocks", grid_blocks)?,
                    params,
                )
            },
            "rtx5090 qsa_select",
        )
    }

    fn attention_sparse_precision(&self, s: &AttnShape) -> AttnPrecision {
        if sparse_mma(s) && !(s.kv == KvFormat::Nvfp4 && sparse_nvfp4_split()) {
            AttnPrecision::F16
        } else {
            AttnPrecision::Exact
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_sparse(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        sel: &CudaBuffer,
        sel_len: usize,
        out: &mut CudaBuffer,
        s: AttnShape,
    ) -> Result<()> {
        if sparse_verify(&s) {
            // Graph steps stage the caches, as the portable kernel does.
            let Some(params) = portable::graph_params(&[k.as_ptr() as i64, v.as_ptr() as i64])?
            else {
                return Ok(());
            };
            let (kernel, label) = if s.kv == KvFormat::Nvfp4 {
                (
                    velox_5090_attention_sparse_verify_nvfp4 as VerifySparseFn,
                    "rtx5090 attention_sparse (nvfp4 verify)",
                )
            } else {
                (
                    velox_5090_attention_sparse_verify_fp8 as VerifySparseFn,
                    "rtx5090 attention_sparse (fp8 verify)",
                )
            };
            // SAFETY: extents validated by CudaBackend (check::attention_sparse); selected
            // positions index rows below kv_len.
            return status(
                unsafe {
                    kernel(
                        q.as_ptr(),
                        k.as_ptr().cast(),
                        v.as_ptr().cast(),
                        sel.as_ptr(),
                        to_i32("sel_len", sel_len)?,
                        out.as_mut_ptr(),
                        to_i32("tokens", s.tokens)?,
                        to_i32("heads", s.heads)?,
                        to_i32("kv_heads", s.kv_heads)?,
                        to_i32("head_dim", s.head_dim)?,
                        s.scale(),
                        velox_core::kv::hadamard_norm(s.head_dim),
                        params,
                    )
                },
                label,
            );
        }
        if !sparse_mma(&s) {
            return portable::attention_sparse(q, k, v, sel, sel_len, out, s);
        }
        // Graph steps stage the caches, as the portable kernel does.
        let Some(params) = portable::graph_params(&[k.as_ptr() as i64, v.as_ptr() as i64])? else {
            return Ok(());
        };
        if s.kv == KvFormat::Nvfp4 {
            // SAFETY: as below.
            return status(
                unsafe {
                    velox_5090_attention_sparse_nvfp4(
                        q.as_ptr(),
                        k.as_ptr().cast(),
                        v.as_ptr().cast(),
                        sel.as_ptr(),
                        to_i32("sel_len", sel_len)?,
                        out.as_mut_ptr(),
                        to_i32("tokens", s.tokens)?,
                        to_i32("heads", s.heads)?,
                        to_i32("kv_heads", s.kv_heads)?,
                        to_i32("head_dim", s.head_dim)?,
                        s.scale(),
                        velox_core::kv::hadamard_norm(s.head_dim),
                        i32::from(sparse_nvfp4_split()),
                        params,
                    )
                },
                "rtx5090 attention_sparse (nvfp4)",
            );
        }
        // SAFETY: extents validated by CudaBackend (check::attention_sparse); selected positions
        // index rows below kv_len.
        status(
            unsafe {
                velox_5090_attention_sparse_fp8(
                    q.as_ptr(),
                    k.as_ptr().cast(),
                    v.as_ptr().cast(),
                    sel.as_ptr(),
                    to_i32("sel_len", sel_len)?,
                    out.as_mut_ptr(),
                    to_i32("tokens", s.tokens)?,
                    to_i32("heads", s.heads)?,
                    to_i32("kv_heads", s.kv_heads)?,
                    to_i32("head_dim", s.head_dim)?,
                    s.scale(),
                    velox_core::kv::hadamard_norm(s.head_dim),
                    params,
                )
            },
            "rtx5090 attention_sparse (fp8)",
        )
    }

    fn attention(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: AttnShape,
    ) -> Result<()> {
        if verify_nvfp4(&s) {
            velox_core::check::attention(q.len(), k.len(), v.len(), out.len(), &s)?;
            // Graph steps stage the caches too: a recording serves any sequence.
            let Some(params) =
                portable::graph_params(&[s.pos0 as i64, k.as_ptr() as i64, v.as_ptr() as i64])?
            else {
                return Ok(()); // graph replay: the recorded launch reads the staged values
            };
            // SAFETY: extents validated above (caches sized for the format).
            return status(
                unsafe {
                    velox_5060_attention_verify_nvfp4(
                        q.as_ptr(),
                        k.as_ptr().cast(),
                        v.as_ptr().cast(),
                        out.as_mut_ptr(),
                        to_i32("tokens", s.tokens)?,
                        to_i32("heads", s.heads)?,
                        to_i32("kv_heads", s.kv_heads)?,
                        to_i32("head_dim", s.head_dim)?,
                        s.pos0 as i32,
                        s.scale(),
                        velox_core::kv::hadamard_norm(s.head_dim),
                        params,
                        to_i32("kv grid", portable::kv_grid(s.kv_len()))?,
                    )
                },
                "rtx5060 attention verify (nvfp4)",
            );
        }
        if self.attention_precision(s) == AttnPrecision::Exact {
            return portable::attention(q, k, v, out, s);
        }
        // SAFETY: extents validated by CudaBackend (check::attention).
        status(
            unsafe {
                velox_5090_attention_prefill(
                    q.as_ptr(),
                    k.as_ptr(),
                    v.as_ptr(),
                    out.as_mut_ptr(),
                    to_i32("tokens", s.tokens)?,
                    to_i32("heads", s.heads)?,
                    to_i32("kv_heads", s.kv_heads)?,
                    to_i32("head_dim", s.head_dim)?,
                    to_i32("pos0", s.pos0)?,
                    s.scale(),
                    i32::from(fp8_pv(&s)),
                )
            },
            "rtx5060 attention prefill",
        )
    }

    /// Only where kv_load + attention would take the FP8 value product over f32 rows (and the
    /// launcher's own limits hold): the direct kernels make exactly those operands from the
    /// NVFP4 rows.
    fn fused_verify_rows(&self) -> usize {
        BATCH_VERIFY_MAX_M
    }
    fn attention_cached_direct(&self, s: AttnShape) -> bool {
        let f32_shape = AttnShape {
            kv: KvFormat::F32,
            ..s
        };
        s.kv == KvFormat::Nvfp4
            && s.head_dim == 256
            && (1..=8).contains(&s.kv_heads)
            && s.heads % s.kv_heads == 0
            && self.attention_precision(f32_shape) == AttnPrecision::Fp8QkFp8Pv
    }

    fn attention_cached(
        &self,
        q: &CudaBuffer,
        k_cache: &CudaBuffer,
        v_cache: &CudaBuffer,
        out: &mut CudaBuffer,
        s: AttnShape,
    ) -> Result<()> {
        if !self.attention_cached_direct(s) {
            return Err(Error::Unsupported("direct cached attention shape".into()));
        }
        // SAFETY: CudaBackend checked the buffers against the shape (check::attention).
        status(
            unsafe {
                velox_5090_attention_prefill_kvnvfp4(
                    q.as_ptr(),
                    k_cache.as_ptr().cast(),
                    v_cache.as_ptr().cast(),
                    out.as_mut_ptr(),
                    to_i32("tokens", s.tokens)?,
                    to_i32("heads", s.heads)?,
                    to_i32("kv_heads", s.kv_heads)?,
                    to_i32("head_dim", s.head_dim)?,
                    to_i32("pos0", s.pos0)?,
                    s.scale(),
                    velox_core::kv::hadamard_norm(s.head_dim),
                )
            },
            "rtx5090 attention prefill (nvfp4 cache)",
        )
    }

    /// Scoring windows take the flash schedule where `attention` does, over f16 operands: E4M3
    /// scores move the candidate distributions a window is read for.
    fn attention_windows_precision(&self, s: AttnShape) -> AttnPrecision {
        if s.kv == KvFormat::F32
            && s.tokens >= FLASH_MIN_TOKENS
            && s.head_dim == 256
            && s.heads % s.kv_heads == 0
            && s.kv_len() <= i32::MAX as usize
        {
            AttnPrecision::F16
        } else {
            AttnPrecision::Exact
        }
    }

    fn attention_windows(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: AttnShape,
        window: usize,
    ) -> Result<()> {
        if self.attention_windows_precision(s) == AttnPrecision::Exact {
            return portable::attention_windows(q, k, v, out, s, window);
        }
        velox_core::check::attention_windows(q.len(), k.len(), v.len(), out.len(), &s, window)?;
        // SAFETY: extents validated above.
        status(
            unsafe {
                velox_5090_attention_windows(
                    q.as_ptr(),
                    k.as_ptr(),
                    v.as_ptr(),
                    out.as_mut_ptr(),
                    to_i32("tokens", s.tokens)?,
                    to_i32("window", window)?,
                    to_i32("heads", s.heads)?,
                    to_i32("kv_heads", s.kv_heads)?,
                    to_i32("head_dim", s.head_dim)?,
                    to_i32("pos0", s.pos0)?,
                    s.scale(),
                )
            },
            "rtx5060 attention windows",
        )
    }

    fn attention_full_precision(&self, s: FullAttnShape) -> AttnPrecision {
        if s.tokens >= FLASH_MIN_TOKENS && s.head_dim <= 128 {
            AttnPrecision::F16
        } else {
            AttnPrecision::Exact
        }
    }

    fn attention_full(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: FullAttnShape,
    ) -> Result<()> {
        if self.attention_full_precision(s) == AttnPrecision::Exact {
            return portable::attention_full(q, k, v, out, s);
        }
        // SAFETY: extents validated by CudaBackend (check::attention_full).
        status(
            unsafe {
                velox_5090_attention_full(
                    q.as_ptr(),
                    k.as_ptr(),
                    v.as_ptr(),
                    out.as_mut_ptr(),
                    to_i32("tokens", s.tokens)?,
                    to_i32("heads", s.heads)?,
                    to_i32("head_dim", s.head_dim)?,
                )
            },
            "rtx5060 attention_full",
        )
    }

    fn vit_scratch(&self, s: VitShape) -> Option<Vec<usize>> {
        if !vit_fused() || s.gelu != GeluKind::Tanh {
            return None;
        }
        let (t, h, heads, inter) = (
            i32::try_from(s.tokens).ok()?,
            i32::try_from(s.hidden).ok()?,
            i32::try_from(s.heads).ok()?,
            i32::try_from(s.intermediate).ok()?,
        );
        // SAFETY: pure size computation.
        let bytes = unsafe { velox_5090_vit_scratch(t, h, heads, inter) };
        (bytes > 0).then(|| vec![(bytes as usize).div_ceil(4)])
    }

    fn vit_layers(
        &self,
        x: &mut CudaBuffer,
        layers: &[VitLayer<'_, CudaBuffer>],
        s: VitShape,
        scratch: &mut [CudaBuffer],
    ) -> Result<()> {
        self.vit_run(x, layers, s, None, scratch)
    }

    fn vit_layers_rope(
        &self,
        x: &mut CudaBuffer,
        layers: &[VitLayer<'_, CudaBuffer>],
        s: VitShape,
        table: &CudaBuffer,
        rope: velox_core::backend::RopePosShape,
        scratch: &mut [CudaBuffer],
    ) -> Result<()> {
        // One rotary block over each whole head (the rope_table's rotate-half layout).
        if rope.rotary_dim != s.head_dim() {
            return Err(Error::Unsupported(format!(
                "fused vit_layers_rope: rotary_dim {} of head_dim {}",
                rope.rotary_dim,
                s.head_dim()
            )));
        }
        self.vit_run(x, layers, s, Some((table, rope.rotary_dim)), scratch)
    }

    fn attention_full_seqs(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: FullAttnShape,
        seqs: usize,
    ) -> Result<()> {
        // A sequence's precision decides the path, as for one image on its own.
        let one = FullAttnShape {
            tokens: s.tokens / seqs.max(1),
            ..s
        };
        if seqs == 0 || self.attention_full_precision(one) == AttnPrecision::Exact {
            return portable::attention_full_seqs(q, k, v, out, s, seqs);
        }
        // SAFETY: extents validated by CudaBackend (check::attention_full_seqs).
        status(
            unsafe {
                velox_5090_attention_full_seqs(
                    q.as_ptr(),
                    k.as_ptr(),
                    v.as_ptr(),
                    out.as_mut_ptr(),
                    to_i32("tokens", one.tokens)?,
                    to_i32("heads", s.heads)?,
                    to_i32("head_dim", s.head_dim)?,
                    to_i32("seqs", seqs)?,
                )
            },
            "rtx5090 attention_full_seqs",
        )
    }

    fn linear_act(&self, w: &WeightView<'_, CudaBuffer>, m: usize) -> ActQuant {
        if stream_format(w, m).is_some() {
            return ActQuant::Bf16;
        }
        if ggml_mmvq(w, m).is_some() {
            return ActQuant::Int8G32;
        }
        if q8_format(w, m).is_some() {
            return ActQuant::Int8G256;
        }
        if m >= ROWSPLIT_MIN_M && w.format.row_split().is_some() {
            return ActQuant::Bf16;
        }
        if gemv_format(w, m).is_some() {
            return ActQuant::Exact;
        }
        if nvfp4_mma(w, m) {
            return ActQuant::Bf16;
        }
        if skinny_iq3(w, m) || (m == 1 && skinny16_format(w, m).is_some()) {
            return ActQuant::Bf16;
        }
        if bf16_skinny(w, m) || bf16_mma(w, m) {
            return ActQuant::Bf16;
        }
        if m <= GEMV_MAX_M {
            return ActQuant::Exact;
        }
        if a16_fp8(w, m) {
            return ActQuant::Bf16;
        }
        if let Some(f) = skinny16_format(w, m) {
            // NVFP4 views the FP4 tensor-core path serves (A4 allowed, 128-row aligned) keep it.
            let a4 = matches!(w.act, ActPolicy::AllowA4 { .. }) && w.row_begin % 128 == 0;
            if f != 0 || !a4 {
                return ActQuant::Bf16;
            }
        }
        match (w.format, w.act) {
            (WeightFormat::Nvfp4, ActPolicy::AllowA4 { divisor })
                if w.k % 128 == 0 && w.row_begin % 128 == 0 =>
            {
                ActQuant::Nvfp4 { divisor }
            }
            (WeightFormat::Fp8RowBf16, ActPolicy::AllowA8 | ActPolicy::AllowA4 { .. })
                if w.k % 64 == 0 =>
            {
                ActQuant::Fp8Row
            }
            _ => ActQuant::Exact,
        }
    }

    fn serves_linears(&self, dsts: &[LinearDst<'_, '_, '_, CudaBuffer>], m: usize) -> bool {
        // Every part in place or a whole destination (`linear`), and something to gain: an int8
        // quantization shared, or a column range written without a copy.
        let parts = || {
            dsts.iter()
                .flat_map(|d| d.parts.iter().map(move |p| (p, d.ld)))
        };
        let shared = parts()
            .filter(|(p, _)| q8_format(&p.w, m).is_some())
            .count()
            > 1
            || parts()
                .filter(|(p, _)| rs_shared(&p.w, m).is_some())
                .count()
                > 1
            || parts()
                .filter(|(p, _)| ggml_mmvq(&p.w, m).is_some())
                .count()
                > 1
            // Whole NVFP4 projections at prefill widths: one quantization pass for all of them
            // (velox_5090_linears_a4).
            || (linears_a4()
                && m > A4_5060_MAX_M
                && parts()
                    .filter(|(p, ld)| {
                        linear_part_whole(p, *ld)
                            && matches!(self.linear_act(&p.w, m), ActQuant::Nvfp4 { .. })
                    })
                    .count()
                    > 1)
            // FP8 projections at decode / verify widths: one grouped stream launch.
            || parts()
                .filter(|(p, _)| stream_group(self.linear_act(&p.w, m), &p.w, m))
                .count()
                > 1
            // Whole FP8-row projections of one K at prefill widths: one quantization of x for all
            // of them (velox_5090_linears_a8). Without this a call made only of such parts (a
            // Qwen4 attention layer's q, gate, k, v and index projections; a GDN layer's qkv and
            // z) went through linears_composed, which quantized x once per part.
            || (m > A8_SHARED_MIN_M && {
                let mut a8 = parts().filter(|(p, ld)| self.a8_shared_part(p, *ld, m));
                a8.next().is_some_and(|(first, _)| a8.any(|(p, _)| p.w.k == first.w.k))
            });
        let ranges = parts().any(|(p, ld)| !linear_part_whole(p, ld));
        (shared || ranges)
            && parts().all(|(p, ld)| {
                linears_in_place(&p.w, m)
                    || linear_part_whole(p, ld)
                    || stream_group(self.linear_act(&p.w, m), &p.w, m)
            })
    }

    fn linears(
        &self,
        x: &CudaBuffer,
        twin: Option<&CudaBuffer>,
        xq: Option<(&CudaBuffer, u32)>,
        dsts: &mut [LinearDst<'_, '_, '_, CudaBuffer>],
        m: usize,
    ) -> Result<()> {
        let mi = to_i32("m", m)?;
        // q4/q5 sliced-K parts: the input's bf16 twin, or one conversion, then each GEMM into its
        // columns.
        let mut xb: *const u8 = twin.map_or(std::ptr::null(), |t| t.as_ptr().cast::<u8>());
        for d in dsts.iter_mut() {
            let ld = d.ld;
            for p in d.parts {
                let Some(f) = rs_shared(&p.w, m) else {
                    continue;
                };
                let w = &p.w;
                if xb.is_null() {
                    // SAFETY: x holds m * k values (CudaBackend::linears checked every part).
                    status(
                        unsafe { velox_5060_bf16_act(x.as_ptr(), mi, w.k as i64, &mut xb) },
                        "rtx5060 bf16 activations",
                    )?;
                }
                // SAFETY: the destination holds m * ld values and col + rows <= ld (checked).
                let y = unsafe { d.y.as_mut_ptr().add(p.col) };
                status(
                    unsafe {
                        velox_5060_linear_rs_sliced_bf16(
                            xb,
                            mi,
                            w.buf.as_ptr().cast::<u8>(),
                            w.parent_rows as i64,
                            w.k as i64,
                            w.row_begin as i64,
                            to_i32("rows", w.rows)?,
                            f,
                            y,
                            ld as i64,
                        )
                    },
                    "rtx5060 linears rs sliced",
                )?;
            }
        }
        // int8 parts: the input's int8 twin when it is in the layout, else one quantization per
        // layout, then each GEMM into its columns.
        for layout in [0, 1] {
            let blob = xq
                .filter(|&(_, l)| l == layout as u32)
                .map(|(b, _)| b.as_ptr().cast::<u8>());
            let mut quantized = false;
            for d in dsts.iter_mut() {
                let ld = d.ld;
                for p in d.parts {
                    let Some(f) = q8_format(&p.w, m).filter(|&f| q8_layout(f) == layout) else {
                        continue;
                    };
                    let w = &p.w;
                    if blob.is_none() && !quantized {
                        // SAFETY: x holds m * k values (CudaBackend::linears checked every part).
                        status(
                            unsafe { velox_5060_q8_quantize(x.as_ptr(), mi, w.k as i64, layout) },
                            "rtx5060 q8 quantize",
                        )?;
                        quantized = true;
                    }
                    let rows = to_i32("rows", w.rows)?;
                    let (wp, pr, k, rb) = (
                        w.buf.as_ptr().cast::<u8>(),
                        w.parent_rows as i64,
                        w.k as i64,
                        w.row_begin as i64,
                    );
                    // SAFETY: the destination holds m * ld values and col + rows <= ld (checked);
                    // the twin holds the blob of [m, k] (checked).
                    let y = unsafe { d.y.as_mut_ptr().add(p.col) };
                    status(
                        unsafe {
                            match (blob, f) {
                                (b, f) if f >= 16 => velox_5060_linear_ggml_q8(
                                    b.unwrap_or(std::ptr::null()),
                                    mi,
                                    wp,
                                    f - 16,
                                    k,
                                    rb,
                                    rows,
                                    y,
                                    ld as i64,
                                    0,
                                ),
                                (Some(q), 3) => velox_5060_linear_iq3_q8_from(
                                    q, mi, wp, pr, k, rb, rows, y, ld as i64,
                                ),
                                (Some(q), _) => velox_5060_linear_rs_q8_from(
                                    q, mi, wp, pr, k, rb, rows, f, y, ld as i64,
                                ),
                                (None, 3) => velox_5060_linear_iq3_q8_pre(
                                    mi, wp, pr, k, rb, rows, y, ld as i64,
                                ),
                                (None, _) => velox_5060_linear_rs_q8_pre(
                                    mi, wp, pr, k, rb, rows, f, y, ld as i64,
                                ),
                            }
                        },
                        "rtx5060 linears q8",
                    )?;
                }
            }
        }
        // GGML parts: one Int8G32 quantization per K, each GEMM into its columns.
        let mut ggml: Option<GgmlAct> = None;
        for d in dsts.iter_mut() {
            let ld = d.ld;
            for p in d.parts {
                let Some(ty) = ggml_mmvq(&p.w, m) else {
                    continue;
                };
                if ggml.as_ref().is_none_or(|a| a.k != p.w.k) {
                    ggml = Some(GgmlAct::new(x, m, p.w.k)?);
                }
                // SAFETY: the destination holds m * ld values and col + rows <= ld (checked).
                let y = unsafe { d.y.as_mut_ptr().add(p.col) };
                ggml.as_ref()
                    .expect("set above")
                    .run(&p.w, ty, m, y, ld, 0)?;
            }
        }
        // Whole-destination NVFP4 parts at prefill widths (the projections of one input, each with
        // its own activation divisor): one pass over x quantizes it for all of them.
        let mut a4: Vec<VeloxA4Part> = Vec::new();
        let mut a4_done: Vec<(usize, usize)> = Vec::new();
        let mut a4_k: Option<usize> = None;
        if linears_a4() && m > A4_5060_MAX_M {
            for (di, d) in dsts.iter_mut().enumerate() {
                let ld = d.ld;
                for (pi, p) in d.parts.iter().enumerate() {
                    let w = &p.w;
                    if q8_format(w, m).is_some()
                        || rs_shared(w, m).is_some()
                        || ggml_mmvq(w, m).is_some()
                        || bf16_skinny(w, m)
                        || p.col != 0
                        || w.rows != ld
                    {
                        continue;
                    }
                    if let ActQuant::Nvfp4 { divisor } = self.linear_act(w, m) {
                        if *a4_k.get_or_insert(w.k) == w.k {
                            a4.push(VeloxA4Part {
                                w: w.buf.as_ptr().cast::<u8>(),
                                parent_rows: w.parent_rows as i64,
                                row_begin: w.row_begin as i64,
                                rows: to_i32("rows", w.rows)?,
                                input_divisor: divisor,
                                y: d.y.as_mut_ptr(),
                            });
                            a4_done.push((di, pi));
                        }
                    }
                }
            }
        }
        if (2..=8).contains(&a4.len()) {
            let k = a4_k.expect("set with the first part");
            // SAFETY: every part's view and destination were checked by CudaBackend::linears
            // (x holds m rows of the parts' common K).
            status(
                unsafe { velox_5090_linears_a4(x.as_ptr(), mi, k as i64, a4.len() as i32, a4.as_ptr()) },
                "rtx5090 linears a4",
            )?;
        } else {
            a4_done.clear();
        }
        // Whole-destination FP8-row parts at prefill widths (a GDN layer's qkv and z): one
        // quantization of x for all of them (velox_5090_linears_a8, bit-identical to each part's
        // own linear_a8).
        if m > A8_SHARED_MIN_M {
            let mut a8: Vec<VeloxA4Part> = Vec::new();
            let mut a8_idx: Vec<(usize, usize)> = Vec::new();
            let mut a8_k: Option<usize> = None;
            for (di, d) in dsts.iter_mut().enumerate() {
                let ld = d.ld;
                for (pi, p) in d.parts.iter().enumerate() {
                    let w = &p.w;
                    if a4_done.contains(&(di, pi))
                        || !self.a8_shared_part(p, ld, m)
                        || *a8_k.get_or_insert(w.k) != w.k
                        || a8.len() == 8
                    {
                        continue;
                    }
                    a8.push(VeloxA4Part {
                        w: w.buf.as_ptr().cast::<u8>(),
                        parent_rows: w.parent_rows as i64,
                        row_begin: w.row_begin as i64,
                        rows: to_i32("rows", w.rows)?,
                        input_divisor: 0.0,
                        y: d.y.as_mut_ptr(),
                    });
                    a8_idx.push((di, pi));
                }
            }
            if a8.len() >= 2 {
                let k = a8_k.expect("set with the first part");
                // SAFETY: every part's view and destination were checked by CudaBackend::linears
                // (x holds m rows of the parts' common K).
                status(
                    unsafe { velox_5090_linears_a8(x.as_ptr(), mi, k as i64, a8.len() as i32, a8.as_ptr()) },
                    "rtx5090 linears a8",
                )?;
                a4_done.extend(a8_idx);
            }
        }
        // FP8 parts at decode / verify widths: one grouped stream launch per K (up to 8 parts each),
        // each part into its columns.
        let mut groups: Vec<(usize, Vec<VeloxStreamPart>)> = Vec::new();
        for (di, d) in dsts.iter_mut().enumerate() {
            let ld = d.ld;
            for (pi, p) in d.parts.iter().enumerate() {
                let w = &p.w;
                if a4_done.contains(&(di, pi)) || !stream_group(self.linear_act(w, m), w, m) {
                    continue;
                }
                // SAFETY: the destination holds m * ld values and col + rows <= ld (checked).
                let part = VeloxStreamPart {
                    w: w.buf.as_ptr().cast::<u8>(),
                    parent_rows: w.parent_rows as i64,
                    row_begin: w.row_begin as i64,
                    rows: to_i32("rows", w.rows)?,
                    y: unsafe { d.y.as_mut_ptr().add(p.col) },
                    ld: ld as i64,
                };
                match groups
                    .iter_mut()
                    .find(|(k, g)| *k == w.k && g.len() < STREAM_GROUP_MAX_PARTS)
                {
                    Some((_, g)) => g.push(part),
                    None => groups.push((w.k, vec![part])),
                }
                a4_done.push((di, pi));
            }
        }
        for (k, g) in &groups {
            // SAFETY: every part's view and destination were checked by CudaBackend::linears (x
            // holds m rows of the parts' common K).
            // Past 16 rows the kernel that stages the activations once per 128 weight rows (GDN's
            // 12288 rows of K 2048 at m=32: 37 us, against 122 us in the streaming one).
            let run = if m <= STREAM_MAX_M {
                velox_5090_linears_stream
            } else {
                velox_5090_linears_a16_fp8
            };
            status(
                unsafe { run(x.as_ptr(), mi, *k as i64, g.len() as i32, g.as_ptr()) },
                "rtx5090 linears fp8 group",
            )?;
        }
        for (di, d) in dsts.iter_mut().enumerate() {
            let ld = d.ld;
            for (pi, p) in d.parts.iter().enumerate() {
                let w = &p.w;
                if q8_format(w, m).is_some()
                    || rs_shared(w, m).is_some()
                    || ggml_mmvq(w, m).is_some()
                    || a4_done.contains(&(di, pi))
                {
                    continue;
                }
                if bf16_skinny(w, m) {
                    // SAFETY: as above.
                    let y = unsafe { d.y.as_mut_ptr().add(p.col) };
                    status(
                        unsafe {
                            velox_5060_linear_bf16_skinny(
                                x.as_ptr(),
                                mi,
                                w.buf.as_ptr().cast::<u8>(),
                                w.k as i64,
                                w.row_begin as i64,
                                to_i32("rows", w.rows)?,
                                y,
                                ld as i64,
                            )
                        },
                        "rtx5060 linears bf16 skinny",
                    )?;
                } else {
                    // serves_linears admitted it as a whole destination.
                    self.linear(x, w, d.y, m)?;
                }
            }
        }
        Ok(())
    }

    /// Int8 twins: the layout the int8 prefill GEMM for `w` reads (q8_layout), for hidden widths
    /// the fused norm handles (a multiple of 256, at most 12288).
    fn int8_twin_layout(&self, w: &WeightView<'_, CudaBuffer>, m: usize) -> Option<u32> {
        (w.k % 256 == 0 && w.k <= 12288)
            .then(|| q8_format(w, m).map(|f| q8_layout(f) as u32))
            .flatten()
    }

    fn int8_twin_slots(&self, m: usize, k: usize, _layout: u32) -> usize {
        let (Ok(mi), Ok(ki)) = (i32::try_from(m), i64::try_from(k)) else {
            return 0;
        };
        // SAFETY: plain value arguments.
        unsafe { velox_5060_q8_act_bytes(mi, ki) }.div_ceil(4)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_rms_norm_q8(
        &self,
        acc: &mut CudaBuffer,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        y: &mut CudaBuffer,
        yq: &mut CudaBuffer,
        layout: u32,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        // SAFETY: CudaBackend::add_rms_norm_q8 checked the extents and the twin's slots.
        status(
            unsafe {
                velox_5060_add_rms_norm_q8(
                    acc.as_mut_ptr(),
                    x.as_ptr(),
                    weight.as_ptr(),
                    y.as_mut_ptr(),
                    yq.as_mut_ptr().cast::<u8>(),
                    layout as i32,
                    to_i32("rows", rows)?,
                    to_i32("dim", dim)?,
                    eps,
                    i32::from(kind == NormKind::Offset),
                )
            },
            "rtx5060 add_rms_norm q8",
        )
    }

    fn linear_q8(
        &self,
        xq: &CudaBuffer,
        layout: u32,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        let Some(f) = q8_format(w, m).filter(|&f| q8_layout(f) as u32 == layout) else {
            return Err(Error::Unsupported("linear_q8 view".into()));
        };
        let (mi, rows) = (to_i32("m", m)?, to_i32("rows", w.rows)?);
        let (q, wp) = (xq.as_ptr().cast::<u8>(), w.buf.as_ptr().cast::<u8>());
        let (pr, k, rb) = (w.parent_rows as i64, w.k as i64, w.row_begin as i64);
        // SAFETY: CudaBackend::linear_q8 checked the twin, view and output extents.
        let code = unsafe {
            if f >= 16 {
                velox_5060_linear_ggml_q8(
                    q,
                    mi,
                    wp,
                    f - 16,
                    k,
                    rb,
                    rows,
                    y.as_mut_ptr(),
                    rows as i64,
                    0,
                )
            } else if f == 3 {
                velox_5060_linear_iq3_q8_from(
                    q,
                    mi,
                    wp,
                    pr,
                    k,
                    rb,
                    rows,
                    y.as_mut_ptr(),
                    rows as i64,
                )
            } else {
                velox_5060_linear_rs_q8_from(
                    q,
                    mi,
                    wp,
                    pr,
                    k,
                    rb,
                    rows,
                    f,
                    y.as_mut_ptr(),
                    rows as i64,
                )
            }
        };
        status(code, "rtx5060 linear q8 twin")
    }

    fn linear_swiglu_q8(
        &self,
        xq: &CudaBuffer,
        layout: u32,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        out: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        if self.linear_swiglu_act(gate, up, m) != Some(ActQuant::Int8G256) || layout != 0 {
            return Err(Error::Unsupported("linear_swiglu_q8 views".into()));
        }
        if ggml_q8_pair(gate, up, m) {
            return self.ggml_swiglu_q8(xq, Some(()), gate, up, out, m);
        }
        // SAFETY: CudaBackend::linear_swiglu_q8 checked the twin, views and output extents.
        status(
            unsafe {
                velox_5060_linear_swiglu_iq3_q8_from(
                    xq.as_ptr().cast::<u8>(),
                    to_i32("m", m)?,
                    gate.buf.as_ptr().cast(),
                    gate.parent_rows as i64,
                    gate.row_begin as i64,
                    up.buf.as_ptr().cast(),
                    up.parent_rows as i64,
                    up.row_begin as i64,
                    gate.k as i64,
                    to_i32("rows", gate.rows)?,
                    out.as_mut_ptr(),
                )
            },
            "rtx5060 linear_swiglu q8 twin",
        )
    }

    fn takes_bf16(&self, w: &WeightView<'_, CudaBuffer>, m: usize) -> bool {
        self.linear_act(w, m) == ActQuant::Bf16 && bf16_in(w, m).is_some()
    }

    fn linear_bf16(
        &self,
        xb: &CudaBuffer,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        let (mi, rows) = (to_i32("m", m)?, to_i32("rows", w.rows)?);
        let (xp, wp) = (xb.as_ptr().cast::<u8>(), w.buf.as_ptr().cast::<u8>());
        let (pr, k, rb) = (w.parent_rows as i64, w.k as i64, w.row_begin as i64);
        let yp = y.as_mut_ptr();
        // SAFETY: CudaBackend::linear_bf16 checked the twin, view and output extents.
        let code = match bf16_in(w, m) {
            Some(Bf16In::Iq3) => unsafe {
                velox_5060_linear_iq3_direct_bf16(xp, mi, wp, pr, k, rb, rows, yp)
            },
            Some(Bf16In::Rs(f)) => unsafe {
                velox_5060_linear_rs_sliced_bf16(xp, mi, wp, pr, k, rb, rows, f, yp, rows as i64)
            },
            Some(Bf16In::Nvfp4) => unsafe {
                velox_5060_linear_nvfp4_sliced_bf16(xp, mi, wp, pr, k, rb, rows, yp)
            },
            Some(Bf16In::Nvfp4Mma) => unsafe {
                velox_5060_linear_nvfp4_mma_bf16(xp, mi, wp, pr, k, rb, rows, yp)
            },
            None => return Err(Error::Unsupported("linear_bf16 view".into())),
        };
        status(code, "rtx5060 linear bf16 twin")
    }

    fn swiglu_twin(
        &self,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        m: usize,
    ) -> bool {
        self.linear_swiglu_act(gate, up, m) == Some(ActQuant::Bf16)
            && gate.format == WeightFormat::Iq3Xxs
            && iq3_direct(m)
    }

    fn linear_swiglu_twin(
        &self,
        xb: &CudaBuffer,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        out: &mut CudaBuffer,
        outb: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        // SAFETY: CudaBackend::linear_swiglu_twin checked the twins, views and output extents.
        status(
            unsafe {
                velox_5060_linear_swiglu_iq3_direct_twin(
                    xb.as_ptr().cast::<u8>(),
                    to_i32("m", m)?,
                    gate.buf.as_ptr().cast(),
                    gate.parent_rows as i64,
                    gate.row_begin as i64,
                    up.buf.as_ptr().cast(),
                    up.parent_rows as i64,
                    up.row_begin as i64,
                    gate.k as i64,
                    to_i32("rows", gate.rows)?,
                    out.as_mut_ptr(),
                    outb.as_mut_ptr().cast(),
                )
            },
            "rtx5060 linear_swiglu twin",
        )
    }

    /// Prefill widths outside recorded steps: the chunked recurrence on bf16 tensor cores (f32
    /// state, bf16 products; ninfer's precision). Qwen3.8 (48 heads, 128 x 128) at 1024 tokens:
    /// 657 us exact f32 -> see the commit. Decode widths and recorded steps stay on main's exact
    /// kernels.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net(
        &self,
        qkv: &CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state_in: Option<&CudaBuffer>,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
        s: velox_core::backend::GdnShape,
    ) -> Result<()> {
        let chunked = s.tokens >= 16
            && s.v_dim % 4 == 0
            && matches!(s.k_dim, 32 | 64 | 128)
            && s.v_heads % s.k_heads == 0
            && graph_mode() == GraphMode::None;
        if chunked {
            let si = state_in.map_or(state.as_ptr(), CudaBuffer::as_ptr);
            // SAFETY: CudaBackend validated the buffers against `s` (check::gdn) before this hook.
            let code = unsafe {
                velox_5060_gdn_chunk(
                    qkv.as_ptr().add(s.row0 * s.qkv_width()),
                    ab.as_ptr().add(s.row0 * 2 * s.v_heads),
                    a_log.as_ptr(),
                    dt_bias.as_ptr(),
                    si,
                    state.as_mut_ptr(),
                    out.as_mut_ptr().add(s.row0 * s.v_heads * s.v_dim),
                    to_i32("tokens", s.tokens)?,
                    to_i32("k_heads", s.k_heads)?,
                    to_i32("v_heads", s.v_heads)?,
                    to_i32("k_dim", s.k_dim)?,
                    to_i32("v_dim", s.v_dim)?,
                )
            };
            return or_fallback(status(code, "rtx5060 gdn chunk"), || {
                portable::gated_delta_net(qkv, ab, a_log, dt_bias, state_in, state, out, s)
            });
        }
        if !gdn_step(qkv, &s) {
            return portable::gated_delta_net(qkv, ab, a_log, dt_bias, state_in, state, out, s);
        }
        let si = state_in.map_or(state.as_ptr(), CudaBuffer::as_ptr);
        let Some(pp) = portable::graph_params(&[si as i64, state.as_mut_ptr() as i64])? else {
            return Ok(());
        };
        // SAFETY: CudaBackend validated the buffers against `s` (check::gdn); `gdn_step` checked
        // the kernel's shape contract, so it launches (no fallback after staging).
        status(
            unsafe {
                velox_5060_gdn_step(
                    qkv.as_ptr().add(s.row0 * s.qkv_width()),
                    ab.as_ptr().add(s.row0 * 2 * s.v_heads),
                    a_log.as_ptr(),
                    dt_bias.as_ptr(),
                    si,
                    state.as_mut_ptr(),
                    out.as_mut_ptr().add(s.row0 * s.v_heads * s.v_dim),
                    to_i32("tokens", s.tokens)?,
                    to_i32("k_heads", s.k_heads)?,
                    to_i32("v_heads", s.v_heads)?,
                    to_i32("k_dim", s.k_dim)?,
                    to_i32("v_dim", s.v_dim)?,
                    pp,
                )
            },
            "rtx5060 gdn step",
        )
    }

    /// [`velox_core::Backend::conv1d_silu_gated_delta_net`]: at prefill widths with 128-wide keys
    /// and a width-4 conv, the prepare pass convolves q and k as it reads them and only the value
    /// channels go through memory (velox_5060_gdn_chunk_conv, bit-identical). Otherwise the two
    /// ops.
    #[allow(clippy::too_many_arguments)]
    fn conv1d_silu_gated_delta_net(
        &self,
        x: &CudaBuffer,
        conv_weight: &CudaBuffer,
        conv_state: &mut CudaBuffer,
        conv_out: &mut CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
        conv: velox_core::backend::ConvShape,
        s: velox_core::backend::GdnShape,
    ) -> Result<()> {
        let fused = s.tokens >= 16
            && s.k_dim == 128
            && s.v_dim % 4 == 0
            && s.v_heads % s.k_heads == 0
            && conv.width == 4
            && conv.channels == s.qkv_width()
            && conv.tokens == s.tokens
            && conv.row0 == s.row0
            && graph_mode() == GraphMode::None;
        if fused {
            // SAFETY: CudaBackend validated the buffers against `conv` (check::conv1d) and `s`
            // (check::gdn, conv_out standing for the qkv rows: x has the same extent) first.
            let code = unsafe {
                velox_5060_gdn_chunk_conv(
                    x.as_ptr().add(s.row0 * s.qkv_width()),
                    conv_weight.as_ptr(),
                    conv_state.as_mut_ptr(),
                    conv_out.as_mut_ptr().add(s.row0 * s.qkv_width()),
                    ab.as_ptr().add(s.row0 * 2 * s.v_heads),
                    a_log.as_ptr(),
                    dt_bias.as_ptr(),
                    state.as_mut_ptr(),
                    out.as_mut_ptr().add(s.row0 * s.v_heads * s.v_dim),
                    to_i32("tokens", s.tokens)?,
                    to_i32("k_heads", s.k_heads)?,
                    to_i32("v_heads", s.v_heads)?,
                    to_i32("k_dim", s.k_dim)?,
                    to_i32("v_dim", s.v_dim)?,
                )
            };
            match status(code, "rtx5060 gdn chunk conv") {
                Err(Error::Unsupported(_)) => {}
                other => return other,
            }
        }
        self.conv1d_silu(x, conv_weight, None, conv_state, conv_out, conv)?;
        self.gated_delta_net(conv_out, ab, a_log, dt_bias, None, state, out, s)
    }

    fn gated_delta_net_sessions(
        &self,
        qkv: &CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        windows: &[velox_core::SessionWindow<'_, CudaBuffer>],
        out: &mut CudaBuffer,
        s: velox_core::backend::GdnShape,
    ) -> Result<()> {
        let one = |w: &velox_core::SessionWindow<'_, CudaBuffer>| velox_core::backend::GdnShape {
            row0: w.row0,
            tokens: w.tokens,
            ..s
        };
        let fits = !windows.is_empty() && windows.len() <= portable::SESSION_WINDOWS;
        if !fits || !windows.iter().all(|w| gdn_step(qkv, &one(w))) {
            for w in windows {
                self.gated_delta_net_out(qkv, ab, a_log, dt_bias, w.state, out, one(w))?;
            }
            return Ok(());
        }
        for w in windows {
            velox_core::check::gdn(
                qkv.len(),
                ab.len(),
                a_log.len(),
                dt_bias.len(),
                w.state.len(),
                out.len(),
                &one(w),
            )?;
        }
        let Some(pp) = portable::session_states(windows)? else {
            return Ok(());
        };
        let table = portable::Sessions::new(windows)?;
        // SAFETY: every window's extents validated above; the shim copies the table.
        status(
            unsafe {
                velox_5060_gdn_step_sessions(
                    qkv.as_ptr(),
                    ab.as_ptr(),
                    a_log.as_ptr(),
                    dt_bias.as_ptr(),
                    &table,
                    out.as_mut_ptr(),
                    to_i32("k_heads", s.k_heads)?,
                    to_i32("v_heads", s.v_heads)?,
                    to_i32("k_dim", s.k_dim)?,
                    to_i32("v_dim", s.v_dim)?,
                    pp,
                )
            },
            "rtx5060 gdn step sessions",
        )
    }

    fn gated_delta_net_out(
        &self,
        qkv: &CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state_in: &CudaBuffer,
        out: &mut CudaBuffer,
        s: velox_core::backend::GdnShape,
    ) -> Result<()> {
        if !gdn_step(qkv, &s) {
            return portable::gated_delta_net_out(qkv, ab, a_log, dt_bias, state_in, out, s);
        }
        let Some(pp) = portable::graph_params(&[state_in.as_ptr() as i64, 0])? else {
            return Ok(());
        };
        // SAFETY: as in `gated_delta_net`; a null state is never written.
        status(
            unsafe {
                velox_5060_gdn_step(
                    qkv.as_ptr().add(s.row0 * s.qkv_width()),
                    ab.as_ptr().add(s.row0 * 2 * s.v_heads),
                    a_log.as_ptr(),
                    dt_bias.as_ptr(),
                    state_in.as_ptr(),
                    std::ptr::null_mut(),
                    out.as_mut_ptr().add(s.row0 * s.v_heads * s.v_dim),
                    to_i32("tokens", s.tokens)?,
                    to_i32("k_heads", s.k_heads)?,
                    to_i32("v_heads", s.v_heads)?,
                    to_i32("k_dim", s.k_dim)?,
                    to_i32("v_dim", s.v_dim)?,
                    pp,
                )
            },
            "rtx5060 gdn step",
        )
    }

    fn swiglu_down(
        &self,
        x: &CudaBuffer,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        down: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        // All NVFP4 at widths the 5090 A4 GEMMs serve (linear_swiglu's and linear's own choices):
        // the SwiGLU epilogue writes the down projection's NVFP4 input directly.
        let (Some(ActQuant::Nvfp4 { divisor }), ActQuant::Nvfp4 { divisor: dd }) =
            (self.linear_swiglu_act(gate, up, m), self.linear_act(down, m))
        else {
            return Err(Error::Unsupported("swiglu_down formats".into()));
        };
        if m <= A4_5060_MAX_M || gate.format != WeightFormat::Nvfp4 || down.k != gate.rows {
            return Err(Error::Unsupported("swiglu_down shape".into()));
        }
        // SAFETY: CudaBackend checked x, the views and y (check::linear for both GEMMs).
        let r = unsafe {
            velox_5090_swiglu_down_a4(
                x.as_ptr(),
                to_i32("m", m)?,
                gate.buf.as_ptr().cast(),
                gate.parent_rows as i64,
                gate.row_begin as i64,
                up.buf.as_ptr().cast(),
                up.parent_rows as i64,
                up.row_begin as i64,
                gate.k as i64,
                to_i32("rows", gate.rows)?,
                divisor,
                down.buf.as_ptr().cast(),
                down.parent_rows as i64,
                down.row_begin as i64,
                to_i32("rows", down.rows)?,
                dd,
                y.as_mut_ptr(),
            )
        };
        // VELOX_ERR_UNSUPPORTED becomes Error::Unsupported: the backend runs the two calls.
        status(r, "rtx5090 swiglu_down a4")
    }

    fn linear_swiglu_act(
        &self,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        m: usize,
    ) -> Option<ActQuant> {
        // Prefill widths of NVFP4 / FP8 gate / up views this branch's A4 / A8 GEMM serves with one
        // rounding.
        let act = self.linear_act(gate, m);
        if m >= SWIGLU_MIN_M
            && matches!(act, ActQuant::Nvfp4 { .. } | ActQuant::Fp8Row)
            && self.linear_act(up, m) == act
            && gate.format == up.format
            && gate.rows == up.rows
            && gate.k == up.k
        {
            return Some(act);
        }
        if stream_swiglu(gate, up, m).is_some() {
            return Some(ActQuant::Bf16);
        }
        // GGML gate / up at prefill widths (one of them may be IQ3_XXS): the int8 prefill kernels,
        // one quantization, the GGML GEMM's epilogue forming silu(gate) * up in place.
        if gate.k == up.k && gate.rows == up.rows && ggml_q8_pair(gate, up, m) {
            return Some(ActQuant::Int8G256);
        }
        // GGML gate / up (GGUF imports): one Int8G32 quantization, the gate GEMM into `out`, the up
        // GEMM's epilogue forming silu(gate) * up in place. (VELOX_GGML_NO_SWIGLU: composed, A/B.)
        static NO_FUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fuse = !*NO_FUSE.get_or_init(|| std::env::var_os("VELOX_GGML_NO_SWIGLU").is_some());
        if fuse
            && gate.k == up.k
            && gate.rows == up.rows
            && ggml_mmvq(gate, m).is_some()
            && ggml_mmvq(up, m).is_some()
        {
            return Some(ActQuant::Int8G32);
        }
        // IQ3_XXS gate / up (the dense MLP) at decode and verify widths: the IQ3 kernels with
        // gate and up rows paired in each MMA tile and SwiGLU in the epilogue.
        let pair = gate.format == WeightFormat::Iq3Xxs
            && up.format == WeightFormat::Iq3Xxs
            && gate.k == up.k
            && gate.rows == up.rows;
        if pair && q8_format(gate, m).is_some() && q8_format(up, m).is_some() {
            // Prefill: the int8 kernel, gate and up paired the same way.
            return Some(ActQuant::Int8G256);
        }
        (pair && (1..=SKINNY16_MAX_M).contains(&m)).then_some(ActQuant::Bf16)
    }

    fn linear_swiglu(
        &self,
        x: &CudaBuffer,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        out: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        if let Some((gb, ub)) = stream_swiglu(gate, up, m) {
            // SAFETY: both views and the output were validated by CudaBackend (check::linear);
            // stream_swiglu checked they are one parent's adjacent halves.
            return status(
                unsafe {
                    velox_5090_linear_swiglu_stream(
                        x.as_ptr(),
                        to_i32("m", m)?,
                        gate.buf.as_ptr().cast(),
                        gate.parent_rows as i64,
                        gate.k as i64,
                        gb as i64,
                        ub as i64,
                        to_i32("rows", gate.rows)?,
                        out.as_mut_ptr(),
                    )
                },
                "rtx5090 linear_swiglu stream",
            );
        }
        let launch = match self.linear_swiglu_act(gate, up, m) {
            None => return Err(Error::Unsupported("linear_swiglu shape".into())),
            Some(ActQuant::Int8G32) => {
                let (tg, tu) = (ggml_mmvq(gate, m), ggml_mmvq(up, m));
                let (Some(tg), Some(tu)) = (tg, tu) else {
                    return Err(Error::Unsupported("ggml swiglu shape".into()));
                };
                // Gate into out, then up with silu(out) * up in its epilogue (same stream order).
                let act = GgmlAct::new(x, m, gate.k)?;
                act.run(gate, tg, m, out.as_mut_ptr(), gate.rows, 0)?;
                return act.run(up, tu, m, out.as_mut_ptr(), gate.rows, 1);
            }
            Some(ActQuant::Nvfp4 { divisor }) => {
                // SAFETY: both views and the output were validated by CudaBackend (check::linear).
                return status(
                    unsafe {
                        velox_5090_linear_swiglu_a4(
                            x.as_ptr(),
                            to_i32("m", m)?,
                            gate.buf.as_ptr().cast(),
                            gate.parent_rows as i64,
                            gate.row_begin as i64,
                            up.buf.as_ptr().cast(),
                            up.parent_rows as i64,
                            up.row_begin as i64,
                            gate.k as i64,
                            to_i32("rows", gate.rows)?,
                            divisor,
                            out.as_mut_ptr(),
                        )
                    },
                    "rtx5090 linear_swiglu a4",
                );
            }
            Some(ActQuant::Fp8Row) => {
                // SAFETY: as above.
                return status(
                    unsafe {
                        velox_5090_linear_swiglu_a8(
                            x.as_ptr(),
                            to_i32("m", m)?,
                            gate.buf.as_ptr().cast(),
                            gate.parent_rows as i64,
                            gate.row_begin as i64,
                            up.buf.as_ptr().cast(),
                            up.parent_rows as i64,
                            up.row_begin as i64,
                            gate.k as i64,
                            to_i32("rows", gate.rows)?,
                            out.as_mut_ptr(),
                        )
                    },
                    "rtx5090 linear_swiglu a8",
                );
            }
            Some(ActQuant::Int8G256) if ggml_q8_pair(gate, up, m) => {
                return self.ggml_swiglu_q8(x, None, gate, up, out, m);
            }
            Some(ActQuant::Int8G256) => velox_5060_linear_swiglu_iq3_q8,
            Some(_) if iq3_direct(m) => velox_5060_linear_swiglu_iq3_direct,
            Some(_) => velox_5060_linear_swiglu_skinny_iq3,
        };
        // SAFETY: both views and the output were validated by CudaBackend (check::linear).
        status(
            unsafe {
                launch(
                    x.as_ptr(),
                    to_i32("m", m)?,
                    gate.buf.as_ptr().cast(),
                    gate.parent_rows as i64,
                    gate.row_begin as i64,
                    up.buf.as_ptr().cast(),
                    up.parent_rows as i64,
                    up.row_begin as i64,
                    gate.k as i64,
                    to_i32("rows", gate.rows)?,
                    out.as_mut_ptr(),
                )
            },
            "rtx5060 linear_swiglu iq3",
        )
    }

    fn linear(
        &self,
        x: &CudaBuffer,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        let (mi, rows) = (to_i32("m", m)?, to_i32("rows", w.rows)?);
        let (pr, k, rb) = (w.parent_rows as i64, w.k as i64, w.row_begin as i64);
        let wp = w.buf.as_ptr().cast::<u8>();
        // linear_act screened the shapes. A launcher refusing one anyway is an error, not a
        // fallback: falling back would change the rounding linear_act reported.
        // SAFETY: extents validated by CudaBackend (check::linear).
        match self.linear_act(w, m) {
            ActQuant::Exact => match gemv_format(w, m) {
                Some(f) => status(
                    unsafe {
                        velox_5060_gemv(x.as_ptr(), mi, wp, pr, k, rb, rows, f, y.as_mut_ptr())
                    },
                    "rtx5060 gemv",
                ),
                None => portable::linear(x, w, y, m),
            },
            ActQuant::Nvfp4 { divisor } if m <= A4_5060_MAX_M => status(
                unsafe {
                    velox_5060_linear_a4(
                        x.as_ptr(),
                        mi,
                        wp,
                        pr,
                        k,
                        rb,
                        rows,
                        divisor,
                        y.as_mut_ptr(),
                    )
                },
                "rtx5060 linear a4",
            ),
            ActQuant::Nvfp4 { divisor } => status(
                unsafe {
                    velox_5090_linear_a4(
                        x.as_ptr(),
                        mi,
                        wp,
                        pr,
                        k,
                        rb,
                        rows,
                        divisor,
                        y.as_mut_ptr(),
                    )
                },
                "rtx5090 linear a4",
            ),
            ActQuant::Fp8Row => status(
                unsafe {
                    velox_5090_linear_a8(x.as_ptr(), mi, wp, pr, k, rb, rows, y.as_mut_ptr())
                },
                "rtx5090 linear a8",
            ),
            ActQuant::Int8G32 => {
                let ty = ggml_mmvq(w, m).ok_or_else(|| Error::Unsupported("ggml shape".into()))?;
                GgmlAct::new(x, m, w.k)?.run(w, ty, m, y.as_mut_ptr(), w.rows, 0)
            }
            ActQuant::Int8G256 => match q8_format(w, m) {
                Some(f) if f >= 16 => {
                    status(
                        unsafe { velox_5060_q8_quantize(x.as_ptr(), mi, k, 0) },
                        "rtx5060 q8 quantize",
                    )?;
                    status(
                        unsafe {
                            velox_5060_linear_ggml_q8(
                                std::ptr::null(),
                                mi,
                                wp,
                                f - 16,
                                k,
                                rb,
                                rows,
                                y.as_mut_ptr(),
                                rows as i64,
                                0,
                            )
                        },
                        "rtx5060 linear ggml q8",
                    )
                }
                Some(3) => status(
                    unsafe {
                        velox_5060_linear_iq3_q8(
                            x.as_ptr(),
                            mi,
                            wp,
                            pr,
                            k,
                            rb,
                            rows,
                            y.as_mut_ptr(),
                        )
                    },
                    "rtx5060 linear iq3 q8",
                ),
                Some(f) => status(
                    unsafe {
                        velox_5060_linear_rs_q8(
                            x.as_ptr(),
                            mi,
                            wp,
                            pr,
                            k,
                            rb,
                            rows,
                            f,
                            y.as_mut_ptr(),
                        )
                    },
                    "rtx5060 linear rs q8",
                ),
                None => Err(Error::Unsupported("int8 linear shape".into())),
            },
            ActQuant::Bf16 => {
                if let Some(f) = stream_format(w, m) {
                    return status(
                        unsafe {
                            velox_5090_linear_stream(x.as_ptr(), mi, wp, pr, k, rb, rows, f, y.as_mut_ptr())
                        },
                        "rtx5090 linear stream",
                    );
                }
                if bf16_skinny(w, m) {
                    return status(
                        unsafe {
                            velox_5060_linear_bf16_skinny(
                                x.as_ptr(),
                                mi,
                                wp,
                                k,
                                rb,
                                rows,
                                y.as_mut_ptr(),
                                rows as i64,
                            )
                        },
                        "rtx5060 linear bf16 skinny",
                    );
                }
                if bf16_mma(w, m) {
                    return status(
                        unsafe {
                            velox_5060_linear_bf16_mma(
                                x.as_ptr(),
                                mi,
                                w.buf.as_ptr().cast(),
                                w.k as i64,
                                w.row_begin as i64,
                                rows,
                                y.as_mut_ptr(),
                                w.rows as i64,
                            )
                        },
                        "rtx5060 linear bf16 mma",
                    );
                }
                if nvfp4_mma(w, m) {
                    return status(
                        unsafe {
                            velox_5060_linear_nvfp4_mma(
                                x.as_ptr(),
                                mi,
                                wp,
                                pr,
                                k,
                                rb,
                                rows,
                                y.as_mut_ptr(),
                            )
                        },
                        "rtx5060 linear nvfp4 mma",
                    );
                }
                if skinny_iq3(w, m) && m > SKINNY16_MAX_M {
                    // Prefill: the staged kernel tiles the tokens itself (64 per weight pass).
                    return status(
                        unsafe {
                            velox_5060_linear_skinny_iq3(
                                x.as_ptr(),
                                mi,
                                wp,
                                pr,
                                k,
                                rb,
                                rows,
                                y.as_mut_ptr(),
                            )
                        },
                        "rtx5060 linear iq3 prefill",
                    );
                }
                if skinny_iq3(w, m) {
                    let direct = iq3_direct(m);
                    // The kernel takes up to 16 rows; larger m runs in blocks.
                    for r0 in (0..m).step_by(SKINNY16_MAX_M) {
                        let mb = to_i32("m", (m - r0).min(SKINNY16_MAX_M))?;
                        // SAFETY: rows r0.. of x and y lie inside the buffers check::linear validated.
                        let (xp, yp) =
                            unsafe { (x.as_ptr().add(r0 * w.k), y.as_mut_ptr().add(r0 * w.rows)) };
                        status(
                            unsafe {
                                if direct {
                                    velox_5060_linear_iq3_direct(xp, mb, wp, pr, k, rb, rows, yp)
                                } else {
                                    velox_5060_linear_skinny_iq3(xp, mb, wp, pr, k, rb, rows, yp)
                                }
                            },
                            "rtx5060 linear iq3",
                        )?;
                    }
                    return Ok(());
                }
                if a16_fp8(w, m) {
                    // The kernel takes up to 64 rows; larger m runs in blocks (activations [m, k],
                    // outputs [m, rows]).
                    for r0 in (0..m).step_by(A16_FP8_BLOCK_M) {
                        let mb = to_i32("m", (m - r0).min(A16_FP8_BLOCK_M))?;
                        // SAFETY: rows r0.. of x and y lie inside the buffers check::linear validated.
                        let (xp, yp) =
                            unsafe { (x.as_ptr().add(r0 * w.k), y.as_mut_ptr().add(r0 * w.rows)) };
                        status(
                            unsafe { velox_5090_linear_a16_fp8(xp, mb, wp, pr, k, rb, rows, yp) },
                            "rtx5090 linear a16 fp8",
                        )?;
                    }
                    return Ok(());
                }
                if let Some(f) = skinny16_format(w, m) {
                    // The kernels take up to 16 rows (q8: 64; the NVFP4 sliced-K kernel: 32, so two
                    // lanes of a batched verify share each weight block's dequantization);
                    // larger m runs in blocks (activations [m, k], outputs [m, rows]).
                    let block = if f == 8 {
                        SKINNY_RS_Q8_MAX_M
                    } else if f == 0 && w.k % 512 == 0 {
                        NVFP4_SLICED_MAX_M
                    } else {
                        SKINNY16_MAX_M
                    };
                    for r0 in (0..m).step_by(block) {
                        let mb = to_i32("m", (m - r0).min(block))?;
                        // SAFETY: rows r0.. of x and y lie inside the buffers check::linear validated.
                        let (xp, yp) =
                            unsafe { (x.as_ptr().add(r0 * w.k), y.as_mut_ptr().add(r0 * w.rows)) };
                        if f == 0 && w.k % 512 == 0 {
                            // NVFP4 with K in whole 512-value tiles: the sliced-K kernel. Measured
                            // at m=8: [5120,6144] 58 vs 90 us, [34816,5120] 293 vs 350 us,
                            // [248320,5120] 2019 vs 2208 us (skinny16).
                            status(
                                unsafe {
                                    velox_5060_linear_nvfp4_sliced(xp, mb, wp, pr, k, rb, rows, yp)
                                },
                                "rtx5060 linear nvfp4 sliced",
                            )?;
                        } else if f == 0 {
                            status(
                                unsafe {
                                    velox_5060_linear_skinny16(xp, mb, wp, pr, k, rb, rows, f, yp)
                                },
                                "rtx5060 linear skinny16",
                            )?;
                        } else {
                            // q4 / q5: the sliced-K kernel (16 rows per block, 4 warps over each
                            // 256-value K tile); q8: the staged 128-row kernel. Measured at m=8: q5
                            // [12288,5120] 123 vs 186 us, q4 [8192,5120] 84 vs 90 us.
                            status(
                                unsafe {
                                    if f == 8 {
                                        velox_5060_linear_skinny_rs(
                                            xp, mb, wp, pr, k, rb, rows, f, yp,
                                        )
                                    } else {
                                        velox_5060_linear_rs_sliced(
                                            xp, mb, wp, pr, k, rb, rows, f, yp,
                                        )
                                    }
                                },
                                "rtx5060 linear rs",
                            )?;
                        }
                    }
                    return Ok(());
                }
                let bits = w.format.row_split().map_or(0, |r| r.bits as i32);
                // This branch's kernel: q8 [6144,5120] m=64 156 vs 230 us, m=512 348 vs 451 us.
                status(
                    unsafe {
                        velox_5090_linear_rowsplit(
                            x.as_ptr(),
                            mi,
                            wp,
                            pr,
                            k,
                            rb,
                            rows,
                            bits,
                            y.as_mut_ptr(),
                        )
                    },
                    "rtx5090 linear rowsplit",
                )
            }
        }
    }
}
