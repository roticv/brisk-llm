//! Mirrors of the parameter structs in kernels.metal, passed with setBytes.

/// A matmul's epilogue.
pub const STORE: u32 = 0;
pub const RESIDUAL: u32 = 1;
pub const SILU_MUL: u32 = 2;
pub const RELU_SQR_MUL: u32 = 3;
pub const GELU_MUL: u32 = 4;
pub const MUL_GELU: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MatmulParams {
    pub rows: u32,
    pub cols: u32,
    pub n: u32,
    pub mode: u32,
    pub write_half: u32,
    pub expert_bytes: u32,
    /// Tiled, storing, without a half copy: rows from `split` on go to the half
    /// output's buffer as floats (0: none).
    pub split: u32,
    /// Grouped: activation row t is row `rows_of[t]` of the input (buffer 8), not row t.
    pub gather: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemvParams {
    pub rows: [u32; 3],
    pub cols: u32,
    pub n: u32,
    pub mode: u32,
    pub paired: u32,
    pub formats: [u32; 3],
    pub interleave: u32,
    pub expert_bytes: u32,
    pub token_block: u32,
    pub split: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NormParams {
    pub dim: u32,
    pub eps: f32,
    pub half_out: u32,
    pub residual: u32,
    pub then_norm: u32,
    pub out_scale: f32,
    pub residual_half: u32,
    /// With then_norm: the next pre-norm's epsilon.
    pub eps_next: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RopeParams {
    pub n: u32,
    pub position0: u32,
    pub head_count: u32,
    pub kv_head_count: u32,
    pub head_dim: u32,
    pub max_context: u32,
    pub eps: f32,
    pub rope_base: f32,
    pub rope_scale: f32,
    pub has_qk_norm: u32,
    pub neox: u32,
    pub has_bias: u32,
    pub has_factors: u32,
    pub has_kv: u32,
    pub value_norm: u32,
    pub rope_dim: u32,
    pub attn_factor: f32,
    /// Slots from here take their rotary positions from the rope_pos table (u32::MAX: none).
    pub mrope_first: u32,
    pub sections: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttentionParams {
    pub n: u32,
    pub position0: u32,
    pub head_count: u32,
    pub kv_head_count: u32,
    pub head_dim: u32,
    pub max_context: u32,
    pub scale: f32,
    pub write_half: u32,
    pub splits: u32,
    pub chunk: u32,
    pub block_tokens: u32,
    pub window: u32,
    pub head_blocks: u32,
    pub heads: u32,
    pub qsa_blocks: u32,
    pub qsa_block: u32,
    pub mask_stride: u32,
    /// A bidirectional image's sliding layers: queries see the slots before this (0: causal).
    pub span_end: u32,
    /// The small kernel walks each token's listed blocks (qsa_list), then its incomplete block.
    pub listed: u32,
    /// The small kernel's splits start here: the window start of the batch's first token,
    /// a multiple of 8 (0 without a window).
    pub base: u32,
    /// The batched kernel: positions between a threadgroup's score rows (SCORE_CHUNK).
    pub score_stride: u32,
}

/// --kv q8: kv_widen_q8's range (positions below `end` of every kv head).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvWidenParams {
    pub kv_heads: u32,
    pub max_context: u32,
    pub head_dim: u32,
    pub end: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QsaParams {
    pub n: u32,
    pub position0: u32,
    pub dim: u32,
    pub heads: u32,
    pub block: u32,
    pub budget: u32,
    pub rope_dim: u32,
    pub mask_stride: u32,
    pub eps: f32,
    pub rope_base: f32,
    pub scale: f32,
    pub mrope_first: u32,
    pub sections: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PleParams {
    pub n: u32,
    pub layers: u32,
    pub dim: u32,
    pub table_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GdnConvParams {
    pub n: u32,
    pub dim: u32,
    pub taps: u32,
    pub snap_first: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GdnStepParams {
    pub n: u32,
    pub qkv_dim: u32,
    pub inner: u32,
    pub heads: u32,
    pub dim: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub eps: f32,
    pub q_scale: f32,
    pub k_heads: u32,
    pub sigmoid_gate: u32,
    pub snap_first: u32,
    pub prepared: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GateParams {
    pub n: u32,
    pub heads: u32,
    pub head_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ConvParams {
    pub n: u32,
    pub dim: u32,
    pub taps: u32,
    pub position0: u32,
    pub write_half: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HcParams {
    pub n: u32,
    pub dim: u32,
    pub streams: u32,
    pub first: u32,
    pub eps: f32,
    pub inv: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeParams {
    pub n: u32,
    pub experts: u32,
    pub used: u32,
    pub dim: u32,
    pub tile: u32,
    pub direct: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NgramConvParams {
    pub n: u32,
    pub dim: u32,
    pub taps: u32,
    pub spacing: u32,
}

// ---- Inkling 2 (inkling.metal) ----

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkNormParams {
    pub dim: u32,
    pub in_stride: u32,
    pub out_stride: u32,
    pub eps: f32,
    pub has_weight: u32,
    pub write_half: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkMixParams {
    pub dim: u32,
    pub states: u32,
    pub queries: u32,
    pub first: u32,
    pub slot_stride: u32,
    pub out_stride: u32,
    pub scale: f32,
    pub pad: u32,
    pub slots: [u32; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkConvParams {
    pub n: u32,
    pub cols: u32,
    pub taps: u32,
    pub position: u32,
    pub hist: u32,
    pub channels: u32,
    pub offset: u32,
    pub heads: u32,
    pub scale: f32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkQkvParams {
    pub n: u32,
    pub position: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub dim: u32,
    pub rel: u32,
    pub rows: u32,
    pub full: u32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub eps: f32,
    pub inv_floor: f32,
    pub alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkAttnParams {
    pub n: u32,
    pub position: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub dim: u32,
    pub rows: u32,
    pub window: u32,
    pub extent: u32,
    pub rel: u32,
    pub splits: u32,
    pub chunk: u32,
    pub write_half: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkRouteParams {
    pub n: u32,
    pub experts: u32,
    pub used: u32,
    pub dim: u32,
    pub direct: u32,
    pub has_bias: u32,
    pub w_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkSituParams {
    pub count: u32,
    pub ff: u32,
    pub beta: f32,
    pub linear_beta: f32,
    pub write_half: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkCombineParams {
    pub n: u32,
    pub used: u32,
    pub dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkGemvParams {
    pub rows: u32,
    pub cols: u32,
    pub n: u32,
    pub expert_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkCtrlParams {
    pub n: u32,
    pub dim: u32,
    pub rank: u32,
    pub count: u32,
    pub region: u32,
    pub eps: f32,
    pub src: [u32; 3],
    pub dst: [u32; 3],
    pub msg: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkNorm3Params {
    pub dim: u32,
    pub region: u32,
    pub eps: f32,
    pub write_half: u32,
    pub src: [u32; 3],
}

/// copy_rows: `rows` rows of `dim` floats into rows `dst_stride` apart, at `dst_offset`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CopyRowsParams {
    pub rows: u32,
    pub dim: u32,
    pub dst_stride: u32,
    pub dst_offset: u32,
}

/// dflash_conv: DFlash-2's dynamic convolution over a block of `n` tokens.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DflashConvParams {
    pub n: u32,
    pub dim: u32,
    pub group: u32,
    pub taps: u32,
    pub side: u32,
    pub residual: u32,
}

/// matmul_mm8: a batch of at most 8 tokens as one 8-token tile.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Mm8Params {
    pub rows: u32,
    pub cols: u32,
    pub n: u32,
    pub mode: u32,
    pub format: u32,
    pub write_half: u32,
}
