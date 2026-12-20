//! What a model needs in memory, before anything is allocated, against what
//! the machine has: a file that does not fit swaps instead of failing, which
//! on a Raspberry Pi turns into an unusable board rather than an error.

use brisk_engine::session::{CHECKPOINTS, SNAPSHOT_STEPS};
use brisk_kernels::dispatch;

use crate::gguf::Gguf;
use crate::model_config::{Architecture, KvType, ModelConfig};
use crate::model_files::lazy_tensor_name;

/// Copies of a recurrent layer's state: the live one, a snapshot before each of
/// the latest batch's last SNAPSHOT_STEPS tokens, and the checkpoints.
const RECURRENT_COPIES: usize = 1 + SNAPSHOT_STEPS + CHECKPOINTS;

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
    /// A drafter named with --draft: a prediction head's file and cache, or a
    /// draft model's session.
    pub drafter: usize,
}

/// "%.2f GB" of a byte count.
pub fn gb(bytes: usize) -> String {
    crate::cio::format_double("%.2f GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

impl MemoryEstimate {
    pub fn total(&self) -> usize {
        self.weights + self.repacked + self.cache + self.scratch + self.drafter
    }

    /// "3.4 GB: 2.8 weights, ..."
    pub fn describe(&self) -> String {
        let drafter = if self.drafter > 0 {
            format!(", {} drafter", gb(self.drafter))
        } else {
            String::new()
        };
        format!(
            "{} ({} weights, {} repacked copies, {} cache, {} scratch{drafter})",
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
    estimate_memory_kv(file, c, repack, max_context, KvType::F16)
}

/// `estimate_memory` with the GPU's K/V cache in `kv` (q8_0: the models
/// `ModelConfig::kv_q8_supported` takes, on the GPU; the CPU's is halves).
pub fn estimate_memory_kv(
    file: &Gguf,
    c: &ModelConfig,
    repack: bool,
    max_context: usize,
    kv: KvType,
) -> MemoryEstimate {
    let kv = if repack { KvType::F16 } else { kv };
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
    let mut widest = 0;
    if c.architecture == Architecture::Inkling2 {
        inkling2(&mut e, c, context, !repack, kv);
        return e;
    }
    for l in 0..c.layer_count as usize {
        // The caches hold halves (the K/V cache `kv` on the GPU).
        if c.layer_is_recurrent(l) {
            // the delta-rule state and the conv ring, with their snapshots from the latest
            // batch and the server's checkpoints of both
            e.cache += RECURRENT_COPIES
                * (c.ssm_v_heads as usize * c.ssm_state as usize * c.ssm_state as usize
                    + (c.ssm_conv as usize - 1) * c.ssm_qkv_dim() as usize)
                * f;
            if c.has_ngram() && l == c.ngram_layer as usize {
                e.cache += RECURRENT_COPIES
                    * (c.ngram_conv as usize - 1)
                    * c.ngram_size as usize
                    * c.residual_dim() as usize
                    * f;
            }
        } else if c.layer_is_conv(l) {
            e.cache += context * embd * 2;
        } else if c.kv_layer_of(l) == l {
            // (the Metal session's sliding layers may keep a ring of the window and a batch)
            let ring = if repack { 0 } else { c.kv_ring_rows(l, context, 512) };
            let rows = c.kv_head_count_of(l) as usize * if ring != 0 { ring } else { context };
            e.cache += 2 * rows * kv.row_bytes(c.head_dim_of(l) as usize);
            if kv == KvType::Q8 {
                // the batched attention's half copy of one layer's keys and values (the largest)
                widest = widest.max(2 * rows * c.head_dim_of(l) as usize * 2);
            }
        }
        if c.architecture == Architecture::Qwen4 && !c.layer_is_recurrent(l) {
            // the indexer's raw and pooled keys
            e.cache += (context + context / c.qsa_block as usize) * c.indexer_dim as usize * f;
        }
    }
    e.scratch += widest;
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
        if c.gemma_moe() {
            // Gemma 4's routed experts: per assignment the input, the gate|up rows, the
            // activation and the output; per token the router's logits and the sum.
            let assignments = batch * c.expert_used as usize;
            e.scratch += assignments * (2 * embd + 3 * c.expert_ff as usize) * f;
            e.scratch += batch * (c.expert_count as usize + embd) * f;
        }
    } else {
        // The Metal session: a batch of 512 tokens with float and half copies of the activations,
        // the batched attention's scores (float) and probabilities (half) for the batch over
        // the context, the small kernel's partials, and the logits.
        let batch = 512;
        e.scratch += batch * (4 * embd + 2 * qdim + 2 * kvdim + ff) * f;
        e.scratch += batch * (embd + qdim + ff) * 2; // half copies
        // the attention scores buffer: 256 threadgroups (or one token block's over every
        // split of the context, if more) x 16 rows (scores + probabilities) of at most
        // 4096 positions (SCORE_CHUNK)
        let splits = context.div_ceil(4096);
        let groups = (0..layers)
            .filter(|&l| c.layer_is_attention(l))
            .map(|l| {
                let rows = if c.head_dim_of(l) > 256 { 8 } else { 16 };
                let group = (c.head_count / c.kv_head_count_of(l).max(1)) as usize;
                c.kv_head_count_of(l) as usize * group.div_ceil(group.min(rows)) * splits
            })
            .max()
            .unwrap_or(0)
            .max(256);
        e.scratch += groups * 16 * context.min(4096) * 6;
        // partials: the small kernel's, or the batched kernel's 16 rows a threadgroup
        e.scratch +=
            (8 * c.head_count as usize * context.div_ceil(128)).max(groups * 16) * (c.head_dim as usize + 2) * f;
        e.scratch += 64 * vocab * f;
        if c.ple_dim != 0 {
            e.scratch += batch * c.ple_dim as usize * layers * f * 3;
        }
        if c.conv_taps != 0 {
            e.scratch += batch * 3 * embd * f;
        }
        if c.architecture == Architecture::Qwen4 {
            // The streams, the mixers' and the n-gram embedding's rows (float and half), and per
            // assignment the expert inputs (float: the per-row gemv's), the gated rows and the outputs.
            let assignments = batch * c.expert_used as usize;
            e.scratch += batch
                * (26 * c.residual_dim() as usize + 6 * c.hc_rank as usize + 10 * embd + 4 * c.expert_count as usize);
            e.scratch += assignments * (8 * embd + 6 * c.expert_ff as usize);
        }
        if c.gemma_moe() {
            // Gemma 4's routed experts: per assignment the activation (float and half) and the
            // output; per token the router's logits and the experts' input (float and half).
            let assignments = batch * c.expert_used as usize;
            e.scratch += assignments * (4 * embd + 6 * c.expert_ff as usize);
            e.scratch += batch * (4 * c.expert_count as usize + 6 * embd);
        }
    }
    e
}

/// Inkling 2's caches and scratch (the CPU session's, `brisk_engine`'s
/// inkling2 module): per cache slot half-precision (or `kv`) keys and values for the
/// context (a ring of the window plus a batch on the sliding layers) and the
/// convolution history; per batch of 256 tokens the activation rows.
/// The CPU session's batches are 256 tokens, the GPU's (`gpu`, unrepacked) 512: the sliding
/// slots' rings hold the window and a batch.
fn inkling2(e: &mut MemoryEstimate, c: &ModelConfig, context: usize, gpu: bool, kv: KvType) {
    let k = &c.inkling;
    let f = size_of::<f32>();
    let embd = c.embedding_dim as usize;
    let layers = c.layer_count as usize;
    let kvdim = c.kv_head_count as usize * c.head_dim as usize;
    let qdim = c.head_count as usize * c.head_dim as usize;
    let batch = if gpu { 512 } else { 256 };
    let ring = context.min(c.sliding_window as usize + batch);
    // (and the server's checkpoints of it)
    let history = (1 + CHECKPOINTS) * (k.conv_taps as usize - 1 + SNAPSHOT_STEPS) * (2 * kvdim + 2 * embd) * f;
    for slot in 0..k.slots(c.layer_count) as usize {
        let rows = if c.layer_slides(k.layer_of_slot(layers, slot)) {
            ring
        } else {
            context
        };
        e.cache += 2 * c.kv_head_count as usize * rows * kv.row_bytes(c.head_dim as usize) + history;
    }
    if kv == KvType::Q8 {
        // a batch's attention reads the slot's keys and values widened to halves (the largest slot's)
        e.scratch += 2 * c.kv_head_count as usize * context * c.head_dim as usize * 2;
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

/// What the OS reports about memory: `available`, what the process could use now
/// without pushing other programs' memory out (free, speculative, the page
/// cache and purgeable memory); `limit`, what it could use at most, once the
/// OS compressed or swapped out the other programs' memory (all but the wired
/// memory and the compressor's own pages). Both 0 when unknown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub available: usize,
    pub limit: usize,
}

pub fn memory() -> Memory {
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: a zeroed statistics record for the kernel to fill, of the size passed;
        // sysctlbyname with a buffer of the size passed.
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
                return Memory::default();
            }
            let mut page: libc::vm_size_t = 0;
            if host_page_size(mach_host_self(), &mut page) != libc::KERN_SUCCESS {
                return Memory::default();
            }
            let mut physical: u64 = 0;
            let mut size = size_of::<u64>();
            if libc::sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&mut physical as *mut u64).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            ) != 0
            {
                return Memory::default();
            }
            // Activity Monitor's accounting: used = wired + app memory (anonymous pages
            // less purgeable) + the compressor's pages; the rest (free, speculative,
            // cached files) can be had without swapping. (The inactive and file-backed
            // counts overlap, so adding them counts pages twice.)
            let pages = |n: u32| n as usize * page;
            let physical = physical as usize;
            let fixed = pages(vm.wire_count) + pages(vm.compressor_page_count);
            let apps = pages(vm.internal_page_count).saturating_sub(pages(vm.purgeable_count));
            let limit = physical.saturating_sub(fixed);
            Memory {
                available: limit.saturating_sub(apps),
                limit,
            }
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        // As the C++ read it: whitespace-separated (key, value, unit) triples until
        // MemAvailable, stopping where a value does not parse.
        let Ok(text) = std::fs::read("/proc/meminfo") else {
            return Memory::default();
        };
        let mut words = text.split(|b| b.is_ascii_whitespace()).filter(|w| !w.is_empty());
        loop {
            let (Some(key), Some(value), Some(_unit)) = (words.next(), words.next(), words.next()) else {
                return Memory::default();
            };
            let Some(value) = std::str::from_utf8(value).ok().and_then(|v| v.parse::<usize>().ok()) else {
                return Memory::default();
            };
            if key == b"MemAvailable:" {
                // (Linux's MemAvailable already counts what can be reclaimed without swapping.)
                return Memory {
                    available: value * 1024,
                    limit: value * 1024,
                };
            }
        }
    }
}

/// How a session of `needed` bytes sits in `m`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// In the available memory (or the memory is unknown).
    Fits,
    /// Only once the OS compressed or swapped out other programs' memory.
    Squeezed,
    /// Past what the process could have at all.
    TooBig,
}

pub fn fit(needed: usize, m: Memory) -> Fit {
    if m.limit == 0 || fits(needed, m.available) {
        Fit::Fits
    } else if fits(needed, m.limit) {
        Fit::Squeezed
    } else {
        Fit::TooBig
    }
}

/// Fails naming the shortfall and a way round it when the estimate (plus a
/// margin for the OS) exceeds what the process could have even with other
/// programs' memory compressed or swapped out; warns on stderr when it fits
/// only that way. `what` is the command, for the message. No-op when
/// BRISK_NO_MEMORY_CHECK is set.
pub fn check_memory(e: &MemoryEstimate, max_context: usize, what: &str) -> Result<(), String> {
    if std::env::var_os("BRISK_NO_MEMORY_CHECK").is_some() {
        return Ok(());
    }
    let m = memory();
    match fit(e.total(), m) {
        Fit::Fits => return Ok(()),
        Fit::Squeezed => {
            crate::cio::write_err(
                format!(
                    "warning: {what} needs about {}; {} is free now, the rest held by other programs, \
                     which the system will compress or swap out (expect it to be slow until it settles)\n",
                    gb(e.total()),
                    gb(m.available)
                )
                .as_bytes(),
            );
            return Ok(());
        }
        Fit::TooBig => {}
    }
    let shortfall = e.total() + MARGIN - m.limit;
    let mut hint = "a smaller file or quantisation".to_string();
    // A shorter context frees most of the cache (and some scratch); say so when that alone would do.
    if shortfall <= e.cache * 7 / 8 && max_context > 512 {
        hint = format!(
            "a shorter context (--ctx; this estimate is for {max_context} tokens and the cache is {}), or {hint}",
            gb(e.cache)
        );
    }
    Err(format!(
        "{what} needs about {} but at most {} can be had (all but the system's wired and compressed \
         memory); running anyway would swap. Try {hint}, or set BRISK_NO_MEMORY_CHECK=1 to proceed regardless.",
        e.describe(),
        gb(m.limit)
    ))
}

/// Memory left to the OS and the page cache by the check.
const MARGIN: usize = 256 << 20;

/// Whether `needed` bytes fit in `available` with the margin.
fn fits(needed: usize, available: usize) -> bool {
    needed + MARGIN <= available
}

/// `--kv`: the GPU's K/V cache in halves, in q8_0, or (auto, the default) in
/// halves unless only q8_0 lets the session fit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvChoice {
    #[default]
    Auto,
    F16,
    Q8,
}

impl KvChoice {
    pub fn parse(text: &str) -> Result<KvChoice, String> {
        match text {
            "auto" => Ok(KvChoice::Auto),
            "f16" => Ok(KvChoice::F16),
            "q8" | "q8_0" => Ok(KvChoice::Q8),
            _ => Err(format!("--kv takes auto, f16 or q8, not '{text}'")),
        }
    }
}

/// auto's choice from the session's needs with each cache type and the
/// memory: q8_0 only where it changes the outcome (it fits in the free memory
/// where halves would push other programs' memory out, or it fits at all where
/// halves cannot); halves otherwise, so that a session's output does not hang
/// on a few hundred megabytes of other programs' memory.
pub fn auto_kv(needed_f16: usize, needed_q8: usize, m: Memory) -> KvType {
    let rank = |f: Fit| match f {
        Fit::Fits => 0,
        Fit::Squeezed => 1,
        Fit::TooBig => 2,
    };
    if rank(fit(needed_q8, m)) < rank(fit(needed_f16, m)) {
        KvType::Q8
    } else {
        KvType::F16
    }
}

/// The cache type a session takes (`choice` resolved: auto as `auto_kv`, which
/// only picks q8_0 on the GPU for a model that supports it, saying so on
/// stderr), checked against the free memory as `check_memory` does, with
/// `drafter` bytes beside the model (`crate::draft::bytes`). An explicit q8
/// elsewhere is an error.
pub fn resolve_kv(
    file: &Gguf,
    c: &ModelConfig,
    gpu: bool,
    max_context: usize,
    choice: KvChoice,
    drafter: usize,
    what: &str,
) -> Result<KvType, String> {
    let supported = gpu && c.kv_q8_supported();
    let kv = match choice {
        KvChoice::F16 => KvType::F16,
        KvChoice::Q8 if !supported => {
            return Err(if gpu {
                "--kv q8 is supported for Qwen4 (qwen4exp) and Inkling 2 (inkling2_loop) only".to_string()
            } else {
                "--kv q8 needs --gpu (the CPU's cache is halves)".to_string()
            });
        }
        KvChoice::Q8 => KvType::Q8,
        KvChoice::Auto if !supported || std::env::var_os("BRISK_NO_MEMORY_CHECK").is_some() => KvType::F16,
        KvChoice::Auto => {
            let f16 = estimate_memory_kv(file, c, false, max_context, KvType::F16).total() + drafter;
            let q8 = estimate_memory_kv(file, c, false, max_context, KvType::Q8).total() + drafter;
            let m = memory();
            let kv = auto_kv(f16, q8, m);
            if kv == KvType::Q8 {
                crate::cio::write_err(
                    format!(
                        "kv cache: q8_0 (f16 at {max_context} tokens needs {}, {} is free)\n",
                        gb(f16),
                        gb(m.available)
                    )
                    .as_bytes(),
                );
            }
            kv
        }
    };
    let e = MemoryEstimate {
        drafter,
        ..estimate_memory_kv(file, c, !gpu, max_context, kv)
    };
    check_memory(&e, max_context, what)?;
    Ok(kv)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: usize = 1 << 30;

    #[test]
    fn a_drafter_is_part_of_the_total() {
        let e = MemoryEstimate {
            weights: 20 * GB,
            cache: GB,
            drafter: 2 * GB,
            ..MemoryEstimate::default()
        };
        assert_eq!(e.total(), 23 * GB);
        assert!(e.describe().ends_with(", 2.00 GB drafter)"), "{}", e.describe());
        let plain = MemoryEstimate { drafter: 0, ..e };
        assert!(!plain.describe().contains("drafter"));
    }

    fn mem(available: usize, limit: usize) -> Memory {
        Memory { available, limit }
    }

    #[test]
    fn fit_tiers() {
        let m = mem(20 * GB, 30 * GB);
        assert_eq!(fit(20 * GB - MARGIN, m), Fit::Fits);
        assert_eq!(fit(20 * GB - MARGIN + 1, m), Fit::Squeezed);
        assert_eq!(fit(30 * GB - MARGIN, m), Fit::Squeezed);
        assert_eq!(fit(30 * GB - MARGIN + 1, m), Fit::TooBig);
        // Unknown memory: no check.
        assert_eq!(fit(100 * GB, Memory::default()), Fit::Fits);
    }

    #[test]
    fn auto_kv_prefers_halves() {
        let m = mem(20 * GB, 30 * GB);
        // f16 fits: halves, whatever q8_0 needs.
        assert_eq!(auto_kv(10 * GB, 9 * GB, m), KvType::F16);
        // Exactly at the margin still fits.
        assert_eq!(auto_kv(20 * GB - MARGIN, 19 * GB, m), KvType::F16);
    }

    #[test]
    fn auto_kv_takes_q8_when_halves_would_squeeze() {
        let m = mem(20 * GB, 30 * GB);
        // q8_0 fits in the free memory, halves would push other programs out.
        assert_eq!(auto_kv(22 * GB, 19 * GB, m), KvType::Q8);
        assert_eq!(auto_kv(20 * GB - MARGIN + 1, 20 * GB - MARGIN, m), KvType::Q8);
        // Halves cannot fit at all, q8_0 can.
        assert_eq!(auto_kv(32 * GB, 29 * GB, m), KvType::Q8);
    }

    #[test]
    fn auto_kv_keeps_halves_when_q8_changes_nothing() {
        let m = mem(20 * GB, 30 * GB);
        // Both squeeze: the output must not hang on other programs' memory.
        assert_eq!(auto_kv(28 * GB, 25 * GB, m), KvType::F16);
    }

    #[test]
    fn auto_kv_keeps_halves_when_nothing_fits_or_memory_is_unknown() {
        // Neither fits at all: halves, for the check to refuse as it always has.
        assert_eq!(auto_kv(40 * GB, 35 * GB, mem(20 * GB, 30 * GB)), KvType::F16);
        // Unknown memory: no check, no switch.
        assert_eq!(auto_kv(30 * GB, 10 * GB, Memory::default()), KvType::F16);
    }

    #[test]
    fn kv_choice_parses() {
        assert_eq!(KvChoice::parse("auto"), Ok(KvChoice::Auto));
        assert_eq!(KvChoice::parse("f16"), Ok(KvChoice::F16));
        assert_eq!(KvChoice::parse("q8"), Ok(KvChoice::Q8));
        assert_eq!(KvChoice::parse("q8_0"), Ok(KvChoice::Q8));
        assert!(KvChoice::parse("q4").is_err());
    }
}
