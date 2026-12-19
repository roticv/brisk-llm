//! A model's configuration: what the engine sizes and indexes by. Parsed from
//! the file's metadata and validated by `brisk::model_config`, which owns the
//! checks; this crate only reads it.

/// Query heads per key/value head, at most (the attention tiles size their
/// query arrays by it, `session::forward_attention`).
pub const MAX_HEADS_PER_KV: u32 = 16;
/// The widest DeltaNet state (`session::forward_recurrent` keeps q, k and d on
/// the stack in arrays of it).
pub const MAX_SSM_STATE: u32 = 256;

/// The model families (numbered as the C++ engine's `brisk::Architecture` was).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    Qwen3 = 0,
    Qwen2 = 1,
    Llama = 2,
    Gemma3 = 3,
    Gemma4 = 4,
    BitNet = 5,
    Phi3 = 6,
    LFM2 = 7,
    SmolLM3 = 8,
    Qwen35 = 9,
    Qwen4 = 10,
    /// Thinking Machines' Inkling 2 (GGUF "inkling2_loop").
    Inkling2 = 11,
    /// Meta's Muse Glimmer 1.5 (GGUF "muse-glimmer").
    Glimmer = 12,
    /// A DFlash-2 drafter (GGUF "dflash" with a selector): drafts a block of
    /// tokens at once from the target's hidden states (Muse Glimmer's).
    DFlash = 13,
}

/// The element type of the GPU's key/value cache (`--kv`): halves, or ggml's
/// q8_0 (blocks of 32 values: a half scale, then 32 signed bytes; 34 bytes),
/// which only the Metal backend's Qwen4 and Inkling 2 sessions take
/// (`ModelConfig::kv_q8_supported`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvType {
    #[default]
    F16,
    Q8,
}

impl KvType {
    /// Bytes of a cache row of `dim` values (dim a multiple of 32 for q8_0).
    pub fn row_bytes(self, dim: usize) -> usize {
        match self {
            KvType::F16 => dim * 2,
            KvType::Q8 => dim / 32 * 34,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            KvType::F16 => "f16",
            KvType::Q8 => "q8_0",
        }
    }
}

/// Inkling 2's own hyperparameters (`inkling` in `ModelConfig`; see the
/// engine's `inkling2` module for what each does). The physical layers are
/// `layer_count`; the loop core [loop_start, loop_end) runs `loop_count`
/// passes, each pass after the first in cache slots of its own after the
/// physical layers'.
/// A DFlash-2 drafter's shape (llama.cpp's dflash2.cpp).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DflashConfig {
    /// The block it was trained on (an anchor token and masks).
    pub block: u32,
    /// The dynamic convolution's taps and its channels per group.
    pub conv_kernel: u32,
    pub conv_group: u32,
    /// The selector's rank and its candidates per position.
    pub rank: u32,
    pub top_k: u32,
    /// The target layers whose inputs (residual rows) it reads, in its fc's order.
    pub target_layers: Vec<u32>,
    /// The mask token filling the block after the anchor.
    pub mask_token: i32,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct InklingConfig {
    /// Rows of the token embedding and output matrices (the vocabulary padded).
    pub vocab_padded: u32,
    /// The L2 bound of each query (after its per-channel scale) and key head.
    pub qk_clip: f32,
    /// The relative-position bias: rel_length features per head, a table of
    /// rel_extent distances on the full-attention layers (sliding_window on
    /// the sliding ones), each head's features clipped to rel_clip.
    pub rel_length: u32,
    pub rel_extent: u32,
    pub rel_clip: f32,
    /// Log-scaled positions on the full-attention layers: q and r are
    /// multiplied by 1 + alpha log(max(1, (pos + 1) / floor)).
    pub log_scale_floor: u32,
    pub log_scale_alpha: f32,
    /// Taps of the short convolutions (the current input and conv_taps - 1 earlier ones).
    pub conv_taps: u32,
    /// Layers per block of the attention residuals.
    pub block_size: u32,
    /// The SITU activation's beta and linear beta.
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    /// The routed experts' weights are renormalised and multiplied by this (0: by 1).
    pub expert_weights_scale: f32,
    pub loop_start: u32,
    pub loop_end: u32,
    pub loop_count: u32,
    /// The rank of the loop controllers' gates.
    pub gate_rank: u32,
}

impl InklingConfig {
    /// Cache slots: the physical layers, then one per core layer for each pass after the first.
    pub fn slots(&self, layers: u32) -> u32 {
        layers + (self.loop_count.max(1) - 1) * (self.loop_end - self.loop_start)
    }

    /// The physical layer cache slot `slot` evaluates.
    pub fn layer_of_slot(&self, layers: usize, slot: usize) -> usize {
        if slot < layers {
            slot
        } else {
            let core = (self.loop_end - self.loop_start) as usize;
            self.loop_start as usize + (slot - layers) % core
        }
    }

    /// The slot of physical core layer `layer` in pass `pass` (0: the layer's own).
    pub fn slot_of(&self, layers: usize, layer: usize, pass: usize) -> usize {
        if pass == 0 {
            return layer;
        }
        let core = (self.loop_end - self.loop_start) as usize;
        layers + (pass - 1) * core + (layer - self.loop_start as usize)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub architecture: Architecture,
    /// The metadata keys' prefix, the file's architecture name and a dot.
    pub prefix: String,
    pub vocab_size: u32,
    pub embedding_dim: u32,
    pub layer_count: u32,
    pub head_count: u32,
    pub kv_head_count: u32,
    pub head_dim: u32,
    pub feed_forward_dim: u32,
    pub context_length: u32,
    pub rope_base: f32,
    pub rms_epsilon: f32,
    pub rope_neox: bool,
    pub rope_factors: Vec<f32>,
    pub rope_factors_short: Vec<f32>,
    pub rope_factors_long: Vec<f32>,
    pub rope_original_context: u32,
    pub rope_dim: u32,
    /// Qwen3.5 and Qwen4: the interleaved multi-section RoPE's sections (pairs
    /// at the token's time, row, column and extra position), which only an
    /// image's tokens tell apart (`crate::mrope`); zeros when the file has none.
    pub rope_sections: [u32; 4],
    pub rope_attn_factor: f32,
    pub sliding_window: u32,
    pub rope_base_local: f32,
    pub rope_scale: f32,
    pub embedding_scale: f32,
    pub final_softcap: f32,
    pub gelu: bool,
    pub sliding_pattern: Vec<u8>,
    pub kv_head_counts: Vec<u32>,
    pub head_dim_local: u32,
    pub kv_from_start: u32,
    pub ff_dims: Vec<u32>,
    pub ple_dim: u32,
    pub attention_scale: f32,
    pub value_norm: bool,
    pub conv_taps: u32,
    pub no_rope_step: u32,
    pub attention_gate: bool,
    /// Muse Glimmer: the attention output is gated by sigmoid of its own
    /// projection of the layer's normed input (`Layer::attention_gate`).
    pub gate_proj: bool,
    /// Muse Glimmer: the token embeddings are RMS-normalised (no weight).
    pub embedding_norm: bool,
    /// The post-attention and post-FFN norms' epsilon (0: rms_epsilon).
    pub post_norm_epsilon: f32,
    /// The logits are multiplied by this before the final soft-cap.
    pub logit_scale: f32,
    pub ssm_state: u32,
    pub ssm_k_heads: u32,
    pub ssm_v_heads: u32,
    pub ssm_inner: u32,
    pub ssm_conv: u32,
    pub ssm_sigmoid_gate: bool,
    pub hc_count: u32,
    pub hc_rank: u32,
    pub expert_count: u32,
    pub expert_used: u32,
    pub expert_ff: u32,
    pub shared_ff: u32,
    pub indexer_heads: u32,
    pub indexer_dim: u32,
    pub qsa_budget: u32,
    pub qsa_block: u32,
    pub ngram_layer: u32,
    pub ngram_size: u32,
    pub ngram_heads: u32,
    pub ngram_dim: u32,
    pub ngram_conv: u32,
    pub ngram_eos: i32,
    /// The token an image's rows hash as (`ple.image_token_id`, else the EOS; -1 without n-grams).
    pub ngram_image: i32,
    pub ngram_multipliers: Vec<u64>,
    pub ngram_offsets: Vec<u64>,
    pub ngram_vocab: Vec<u64>,
    pub mtp: bool,
    pub mtp_block: u32,
    pub inkling: InklingConfig,
    pub dflash: DflashConfig,
}

impl ModelConfig {
    /// The defaults of the C++ struct's members.
    pub fn new(architecture: Architecture, prefix: String) -> ModelConfig {
        ModelConfig {
            architecture,
            prefix,
            vocab_size: 0,
            embedding_dim: 0,
            layer_count: 0,
            head_count: 0,
            kv_head_count: 0,
            head_dim: 0,
            feed_forward_dim: 0,
            context_length: 0,
            rope_base: 0.0,
            rms_epsilon: 0.0,
            rope_neox: true,
            rope_factors: Vec::new(),
            rope_factors_short: Vec::new(),
            rope_factors_long: Vec::new(),
            rope_original_context: 0,
            rope_dim: 0,
            rope_sections: [0; 4],
            rope_attn_factor: 1.0,
            sliding_window: 0,
            rope_base_local: 10000.0,
            rope_scale: 1.0,
            embedding_scale: 1.0,
            final_softcap: 0.0,
            gelu: false,
            sliding_pattern: Vec::new(),
            kv_head_counts: Vec::new(),
            head_dim_local: 0,
            kv_from_start: 0,
            ff_dims: Vec::new(),
            ple_dim: 0,
            attention_scale: 0.0,
            value_norm: false,
            conv_taps: 0,
            no_rope_step: 0,
            attention_gate: false,
            gate_proj: false,
            embedding_norm: false,
            post_norm_epsilon: 0.0,
            logit_scale: 1.0,
            ssm_state: 0,
            ssm_k_heads: 0,
            ssm_v_heads: 0,
            ssm_inner: 0,
            ssm_conv: 0,
            ssm_sigmoid_gate: false,
            hc_count: 0,
            hc_rank: 0,
            expert_count: 0,
            expert_used: 0,
            expert_ff: 0,
            shared_ff: 0,
            indexer_heads: 0,
            indexer_dim: 0,
            qsa_budget: 0,
            qsa_block: 0,
            ngram_layer: 0,
            ngram_size: 0,
            ngram_heads: 0,
            ngram_dim: 0,
            ngram_conv: 0,
            ngram_eos: -1,
            ngram_image: -1,
            ngram_multipliers: Vec::new(),
            ngram_offsets: Vec::new(),
            ngram_vocab: Vec::new(),
            mtp: false,
            mtp_block: 0,
            inkling: InklingConfig::default(),
            dflash: DflashConfig::default(),
        }
    }

    // The helpers the engine sizes and indexes by.

    pub fn rope_dim_of(&self) -> u32 {
        if self.rope_dim != 0 {
            self.rope_dim
        } else {
            self.head_dim
        }
    }

    pub fn layer_slides(&self, layer: usize) -> bool {
        if !self.sliding_pattern.is_empty() {
            return self.sliding_pattern[layer] != 0;
        }
        self.sliding_window != 0 && layer % 6 != 5
    }

    /// The rows per kv head of a sliding layer's K/V cache on the GPU when it
    /// keeps a ring of the window and a batch of `batch` tokens rather than the
    /// context (Muse Glimmer; position p at row p % rows): 0 when the layer keeps
    /// every position (a global layer, another model, a context within the ring).
    pub fn kv_ring_rows(&self, layer: usize, context: usize, batch: usize) -> usize {
        if self.architecture != Architecture::Glimmer || self.sliding_window == 0 || !self.layer_slides(layer) {
            return 0;
        }
        let rows = (self.sliding_window as usize + batch).next_multiple_of(8);
        if rows >= context { 0 } else { rows }
    }

    pub fn kv_head_count_of(&self, layer: usize) -> u32 {
        if self.kv_head_counts.is_empty() {
            self.kv_head_count
        } else {
            self.kv_head_counts[layer]
        }
    }

    pub fn layer_is_conv(&self, layer: usize) -> bool {
        self.kv_head_count_of(layer) == 0
    }

    pub fn has_recurrent(&self) -> bool {
        matches!(self.architecture, Architecture::Qwen35 | Architecture::Qwen4) && !self.mtp
    }

    pub fn layer_is_recurrent(&self, layer: usize) -> bool {
        self.has_recurrent() && self.kv_head_count_of(layer) == 0
    }

    pub fn ssm_qkv_dim(&self) -> u64 {
        2 * u64::from(self.ssm_k_heads) * u64::from(self.ssm_state) + u64::from(self.ssm_inner)
    }

    pub fn ssm_v_dim(&self) -> u32 {
        self.ssm_inner.checked_div(self.ssm_v_heads).unwrap_or(0)
    }

    pub fn residual_dim(&self) -> u64 {
        u64::from(self.embedding_dim) * u64::from(if self.hc_count == 0 { 1 } else { self.hc_count })
    }

    /// Whether the GPU session can hold this model's key/value cache in q8_0
    /// (`KvType::Q8`): Qwen4 and Inkling 2, with head sizes in multiples of 32.
    pub fn kv_q8_supported(&self) -> bool {
        matches!(self.architecture, Architecture::Qwen4 | Architecture::Inkling2)
            && self.head_dim % 32 == 0
            && (self.head_dim_local == 0 || self.head_dim_local % 32 == 0)
    }

    /// Gemma 4's mixture-of-experts variant: every layer's FFN is the dense MLP
    /// beside the routed experts.
    pub fn gemma_moe(&self) -> bool {
        self.architecture == Architecture::Gemma4 && self.expert_count > 0
    }

    pub fn has_ngram(&self) -> bool {
        self.ngram_heads != 0
    }

    /// The post-attention and post-FFN norms' epsilon.
    pub fn post_eps(&self) -> f32 {
        if self.post_norm_epsilon != 0.0 {
            self.post_norm_epsilon
        } else {
            self.rms_epsilon
        }
    }

    pub fn layer_has_rope(&self, layer: usize) -> bool {
        self.no_rope_step == 0 || (layer + 1) % self.no_rope_step as usize != 0
    }

    pub fn head_dim_of(&self, layer: usize) -> u32 {
        if self.head_dim_local != 0 && self.layer_slides(layer) {
            self.head_dim_local
        } else {
            self.head_dim
        }
    }

    pub fn kv_layer_of(&self, layer: usize) -> usize {
        let start = self.kv_from_start as usize;
        if start == 0 || layer < start {
            return layer;
        }
        start - if self.layer_slides(layer) { 2 } else { 1 }
    }

    pub fn ff_dim_of(&self, layer: usize) -> u32 {
        if self.ff_dims.is_empty() {
            self.feed_forward_dim
        } else {
            self.ff_dims[layer]
        }
    }

    /// Whether the engine treats the layer as full attention (not LFM2's
    /// convolution or a Qwen3.5/4 DeltaNet layer).
    pub fn layer_is_attention(&self, layer: usize) -> bool {
        self.kv_head_count_of(layer) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_sliding_layers_keep_a_ring() {
        let mut c = ModelConfig::new(Architecture::Glimmer, "muse-glimmer".to_string());
        c.sliding_window = 2048;
        c.sliding_pattern = vec![1, 1, 1, 0];
        // the window and a batch, on the sliding layers only
        assert_eq!(c.kv_ring_rows(0, 32768, 512), 2560);
        assert_eq!(c.kv_ring_rows(3, 32768, 512), 0);
        // rounded to whole blocks of 8 positions
        assert_eq!(c.kv_ring_rows(1, 32768, 509), 2560);
        // a context the ring would not shrink
        assert_eq!(c.kv_ring_rows(0, 2560, 512), 0);
        // other models keep the context
        let mut g = c.clone();
        g.architecture = Architecture::Gemma3;
        assert_eq!(g.kv_ring_rows(0, 32768, 512), 0);
    }
}
