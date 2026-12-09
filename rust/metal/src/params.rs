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
