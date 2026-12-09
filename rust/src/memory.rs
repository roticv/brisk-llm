//! What a model needs in memory, before anything is allocated, against what
//! the machine has: a file that does not fit swaps instead of failing, which
//! on a Raspberry Pi turns into an unusable board rather than an error.

use brisk_kernels::dispatch;

use crate::gguf::Gguf;
use crate::model_config::{Architecture, ModelConfig};
use crate::model_files::lazy_tensor_name;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryEstimate {
    /// The file's tensors (mapped; resident while in use).
    pub weights: usize,
    /// Copies of the matrices in the CPU kernels' grouped layouts.
    pub repacked: usize,
    /// K/V (and convolution) state for the context.
    pub cache: usize,
    /// Activation buffers, scores, logits.
    pub scratch: usize,
}

/// "%.2f GB" of a byte count.
pub fn gb(bytes: usize) -> String {
    crate::cio::format_double("%.2f GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

impl MemoryEstimate {
    pub fn total(&self) -> usize {
        self.weights + self.repacked + self.cache + self.scratch
    }

    /// "3.4 GB: 2.8 weights, ..."
    pub fn describe(&self) -> String {
        format!(
            "{} ({} weights, {} repacked copies, {} cache, {} scratch)",
            gb(self.total()),
            gb(self.weights),
            gb(self.repacked),
            gb(self.cache),
            gb(self.scratch)
        )
    }
}

/// Whether the CPU path makes a grouped copy of a matrix of this type (`model::load`).
fn repacks(kind: u32) -> bool {
    matches!(kind, 2 | 6 | 12 | 14 | 35) // Q4_0, Q5_0, Q4_K, Q6_K, TQ2_0
}

/// The estimate for running `file` with a session of `max_context` tokens on
/// the CPU (repack = true; the GPU takes the weights in place).
pub fn estimate_memory(file: &Gguf, c: &ModelConfig, repack: bool, max_context: usize) -> MemoryEstimate {
    let mut e = MemoryEstimate::default();
    let grouped = repack && dispatch::prefers_q4_0x4();
    let lazy = lazy_tensor_name(file).unwrap_or(""); // read a few rows per token: left to the page cache
    for t in &file.tensors {
        if t.name == lazy.as_bytes() {
            continue;
        }
        e.weights += t.data.len();
        // Matrices (2-D, a multiple of 4 rows) of the repacked formats get a same-size copy;
        // the token embedding is read by rows and the per-layer table too, so neither does.
        if grouped
            && t.dims.len() == 2
            && t.dims[1] % 4 == 0
            && repacks(t.kind)
            && t.name != b"token_embd.weight"
            && t.name != b"per_layer_token_embd.weight"
        {
            e.repacked += t.data.len();
        }
        // F16 tensors and BF16 vectors are widened to float; BF16 matrices are used in place.
        let bf16_matrix = t.kind == 30 && t.dims.len() == 2 && !t.name.ends_with(b"ple_conv1d.weight");
        if t.kind == 1 || (t.kind == 30 && !bf16_matrix) {
            e.repacked += t.data.len(); // widened to float
        }
    }
    let context_length = c.context_length as usize;
    let context = (if max_context == 0 { context_length } else { max_context }).min(context_length);
    let f = size_of::<f32>();
    let embd = c.embedding_dim as usize;
    if c.architecture == Architecture::Inkling2 {
        inkling2(&mut e, c, context, !repack);
        return e;
    }
    for l in 0..c.layer_count as usize {
        // The caches hold halves.
        if c.layer_is_recurrent(l) {
            // the delta-rule state and the conv ring, plus the snapshot of both
            e.cache += 2
                * (c.ssm_v_heads as usize * c.ssm_state as usize * c.ssm_state as usize
                    + (c.ssm_conv as usize - 1) * c.ssm_qkv_dim() as usize)
                * f;
            if c.has_ngram() && l == c.ngram_layer as usize {
                e.cache += 2 * (c.ngram_conv as usize - 1) * c.ngram_size as usize * c.residual_dim() as usize * f;
            }
        } else if c.layer_is_conv(l) {
            e.cache += context * embd * 2;
        } else if c.kv_layer_of(l) == l {
            e.cache += 2 * c.kv_head_count_of(l) as usize * c.head_dim_of(l) as usize * context * 2;
        }
        if c.architecture == Architecture::Qwen4 && !c.layer_is_recurrent(l) {
            // the indexer's raw and pooled keys
            e.cache += (context + context / c.qsa_block as usize) * c.indexer_dim as usize * f;
        }
    }
    // Scratch, following each backend's allocations (the CPU and Metal sessions).
    let qdim = c.head_count as usize * c.head_dim as usize;
    let kvdim = c.kv_head_count as usize * c.head_dim as usize;
    let ff = c.feed_forward_dim as usize;
    let vocab = c.vocab_size as usize;
    let layers = c.layer_count as usize;
    if repack {
        // CPU Session: a batch of 256 tokens; the scores are allocated per batch over the context.
        let batch = 256;
        e.scratch += batch * (4 * embd + 2 * qdim + kvdim + 2 * ff) * f;
        e.scratch += batch * c.head_count as usize * context * f; // scores
        e.scratch += 64 * vocab * f; // logits for scored tokens
        if c.ple_dim != 0 {
            e.scratch += batch * c.ple_dim as usize * layers * f * 2;
        }
        if c.conv_taps != 0 {
            e.scratch += batch * 3 * embd * f;
        }
        if c.has_recurrent() {
            e.scratch += batch * (2 * c.ssm_qkv_dim() as usize + c.ssm_inner as usize + 4 * qdim) * f;
        }
        if c.architecture == Architecture::Qwen4 {
            // The hyper-connection streams and mixers, the n-gram embedding, the experts' rows.
            let assignments = batch * c.expert_used as usize;
            e.scratch += batch * (8 * c.residual_dim() as usize + 2 * embd + c.expert_count as usize) * f;
            e.scratch += assignments * (2 * embd + 2 * c.expert_ff as usize) * f;
        }
    } else {
        // The Metal session: a batch of 512 tokens with float and half copies of the activations,
        // the batched attention's scores (float) and probabilities (half) for the batch over
        // the context, the small kernel's partials, and the logits.
        let batch = 512;
        e.scratch += batch * (4 * embd + 2 * qdim + 2 * kvdim + ff) * f;
        e.scratch += batch * (embd + qdim + ff) * 2; // half copies
        // the attention scores buffer: 256 threadgroups x 16 rows (scores + probabilities)
        e.scratch += 256 * 16 * context * 6;
        e.scratch += 8 * c.head_count as usize * context.div_ceil(128) * (c.head_dim as usize + 2) * f; // partials
        e.scratch += 64 * vocab * f;
        if c.ple_dim != 0 {
            e.scratch += batch * c.ple_dim as usize * layers * f * 3;
        }
        if c.conv_taps != 0 {
            e.scratch += batch * 3 * embd * f;
        }
        if c.architecture == Architecture::Qwen4 {
            // The streams, the mixers' and the n-gram embedding's rows (float and half), and per
            // assignment the expert inputs (float and half), the gated rows and the outputs.
            let assignments = batch * c.expert_used as usize;
            e.scratch += batch
                * (26 * c.residual_dim() as usize + 6 * c.hc_rank as usize + 10 * embd + 4 * c.expert_count as usize);
            e.scratch += assignments * (10 * embd + 6 * c.expert_ff as usize);
        }
    }
    e
}

/// Inkling 2's caches and scratch (the CPU session's, `brisk_engine`'s
/// inkling2 module): per cache slot half-precision keys and values for the
/// context (a ring of the window plus a batch on the sliding layers) and the
/// convolution history; per batch of 256 tokens the activation rows.
/// The CPU session's batches are 256 tokens, the GPU's (`gpu`, unrepacked) 512: the sliding
/// slots' rings hold the window and a batch.
fn inkling2(e: &mut MemoryEstimate, c: &ModelConfig, context: usize, gpu: bool) {
    let k = &c.inkling;
    let f = size_of::<f32>();
    let embd = c.embedding_dim as usize;
    let layers = c.layer_count as usize;
    let kvdim = c.kv_head_count as usize * c.head_dim as usize;
    let qdim = c.head_count as usize * c.head_dim as usize;
    let batch = if gpu { 512 } else { 256 };
    let ring = context.min(c.sliding_window as usize + batch);
    let history = (k.conv_taps as usize - 1 + 8) * (2 * kvdim + 2 * embd) * f;
    for slot in 0..k.slots(c.layer_count) as usize {
        let rows = if c.layer_slides(k.layer_of_slot(layers, slot)) {
            ring
        } else {
            context
        };
        e.cache += 2 * kvdim * rows * 2 + history;
    }
    let used = c.expert_used as usize;
    let rel = k.rel_length as usize * c.head_count as usize;
    e.scratch += batch * (25 * embd + 5 * qdim + 6 * kvdim + rel + c.expert_count as usize) * f;
    e.scratch += batch * used * (2 * embd + 3 * c.expert_ff as usize) * f;
    e.scratch += 64 * c.vocab_size as usize * f; // logits for scored tokens
}

#[cfg(target_vendor = "apple")]
unsafe extern "C" {
    fn mach_host_self() -> libc::mach_port_t;
    fn host_page_size(host: libc::mach_port_t, size: *mut libc::vm_size_t) -> libc::kern_return_t;
}

/// Memory the process could use now without swapping: free plus reclaimable
/// page cache, as the OS reports it. 0 when unknown.
pub fn available_memory() -> usize {
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: a zeroed statistics record for the kernel to fill, of the size passed.
        unsafe {
            let mut vm: libc::vm_statistics64 = std::mem::zeroed();
            let mut count = libc::HOST_VM_INFO64_COUNT;
            if libc::host_statistics64(
                mach_host_self(),
                libc::HOST_VM_INFO64,
                (&mut vm as *mut libc::vm_statistics64).cast(),
                &mut count,
            ) != libc::KERN_SUCCESS
            {
                return 0;
            }
            let mut page: libc::vm_size_t = 0;
            if host_page_size(mach_host_self(), &mut page) != libc::KERN_SUCCESS {
                return 0;
            }
            // Free, inactive (reclaimable) and the file-backed pages the kernel can drop.
            vm.free_count
                .wrapping_add(vm.inactive_count)
                .wrapping_add(vm.external_page_count) as usize
                * page
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        // As the C++ read it: whitespace-separated (key, value, unit) triples until
        // MemAvailable, stopping where a value does not parse.
        let Ok(text) = std::fs::read("/proc/meminfo") else {
            return 0;
        };
        let mut words = text.split(|b| b.is_ascii_whitespace()).filter(|w| !w.is_empty());
        loop {
            let (Some(key), Some(value), Some(_unit)) = (words.next(), words.next(), words.next()) else {
                return 0;
            };
            let Some(value) = std::str::from_utf8(value).ok().and_then(|v| v.parse::<usize>().ok()) else {
                return 0;
            };
            if key == b"MemAvailable:" {
                return value * 1024;
            }
        }
    }
}

/// Fails naming the shortfall and a way round it when the estimate (plus a
/// margin for the OS) exceeds the available memory; `what` is the command,
/// for the message. No-op when BRISK_NO_MEMORY_CHECK is set.
pub fn check_memory(e: &MemoryEstimate, max_context: usize, what: &str) -> Result<(), String> {
    if std::env::var_os("BRISK_NO_MEMORY_CHECK").is_some() {
        return Ok(());
    }
    let available = available_memory();
    if available == 0 {
        return Ok(());
    }
    let margin = 256usize << 20; // left to the OS and the page cache
    if e.total() + margin <= available {
        return Ok(());
    }
    let shortfall = e.total() + margin - available;
    let mut hint = "a smaller file or quantisation".to_string();
    // A shorter context frees most of the cache (and some scratch); say so when that alone would do.
    if shortfall <= e.cache * 7 / 8 && max_context > 512 {
        hint = format!(
            "a shorter context (--ctx; this estimate is for {max_context} tokens and the cache is {}), or {hint}",
            gb(e.cache)
        );
    }
    Err(format!(
        "{what} needs about {} but {} is available; running anyway would swap. Try {hint}, or set \
         BRISK_NO_MEMORY_CHECK=1 to proceed regardless.",
        e.describe(),
        gb(available)
    ))
}
