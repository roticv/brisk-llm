//! The model files brisk is checked against (tokenizer, perplexity and chat
//! template against llama.cpp; pinned), by short name, for `brisk pull`, and
//! their download.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const HF: &str = "https://huggingface.co/";

pub struct Entry {
    /// What `brisk pull` takes.
    pub name: &'static str,
    /// The file name under models/ (a split model's first shard).
    pub file: &'static str,
    /// Where it comes from, under huggingface.co.
    pub url: &'static str,
    /// Its size, checked after the download (a split model's: all shards).
    pub bytes: u64,
    /// Family and what the file is for.
    pub note: &'static str,
    /// A split model (name-00001-of-0000N.gguf): each shard's size, in order.
    /// The other shards' names and URLs are the first's with the shard number
    /// replaced. Empty for a single file.
    pub shard_bytes: &'static [u64],
}

// The shards of ggml-org's Qwen4-35B-A3B Q4_K_M (2026-12-04): metadata, then most of the
// tensors (the 11.5 GB n-gram table among them), then the rest.
const QWEN4_SHARDS: [u64; 3] = [10948032, 27989660224, 4897230240];

const fn entry(name: &'static str, file: &'static str, url: &'static str, bytes: u64, note: &'static str) -> Entry {
    Entry {
        name,
        file,
        url,
        bytes,
        note,
        shard_bytes: &[],
    }
}

/// Verified files: each tokenizes identically to llama.cpp on the test corpus,
/// matches its perplexity, renders the chat template it does, and is pinned in
/// tests/perplexity_pins.json. Sizes are the published files' (2026-10-24).
pub static CATALOG: [Entry; 20] = [
    entry(
        "qwen3-0.6b",
        "Qwen3-0.6B-Q4_0.gguf",
        "unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf",
        382156480,
        "Qwen3 0.6B, Q4_0 (Q6_K embedding): the smallest; the CI's file",
    ),
    entry(
        "qwen3-1.7b",
        "Qwen3-1.7B-Q4_0.gguf",
        "unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_0.gguf",
        1056782912,
        "Qwen3 1.7B, Q4_0",
    ),
    entry(
        "qwen3-1.7b-k",
        "Qwen3-1.7B-Q4_K_M.gguf",
        "unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
        1107409472,
        "Qwen3 1.7B, Q4_K_M",
    ),
    entry(
        "qwen2.5-1.5b",
        "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        "bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        986048768,
        "Qwen2.5 1.5B Instruct, Q4_K_M",
    ),
    entry(
        "deepseek-r1-1.5b",
        "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        1117320800,
        "DeepSeek-R1 distilled into Qwen2.5 1.5B, Q4_K_M (a reasoning model: it thinks before answering)",
    ),
    entry(
        "llama-3.2-1b",
        "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        807694464,
        "Llama 3.2 1B Instruct, Q4_K_M",
    ),
    entry(
        "llama-3.2-3b",
        "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        2019377696,
        "Llama 3.2 3B Instruct, Q4_K_M",
    ),
    entry(
        "mistral-7b",
        "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        "bartowski/Mistral-7B-Instruct-v0.3-GGUF/resolve/main/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        4372812000,
        "Mistral 7B Instruct v0.3, Q4_K_M (4.4 GB: not for a 4 GB Pi)",
    ),
    entry(
        "smollm2-1.7b",
        "SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
        "bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
        1055609824,
        "SmolLM2 1.7B Instruct, Q4_K_M",
    ),
    entry(
        "gemma-3-1b",
        "gemma-3-1b-it-Q4_K_M.gguf",
        "ggml-org/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf",
        806058240,
        "Gemma 3 1B instruction-tuned, Q4_K_M",
    ),
    entry(
        "gemma-4-e2b",
        "gemma-4-E2B-it-Q4_0.gguf",
        "ggml-org/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_0.gguf",
        2841481184,
        "Gemma 4 E2B instruction-tuned, Q4_0 (2.8 GB: fits a 4 GB Pi with --ctx 1024)",
    ),
    entry(
        "gemma-4-e4b",
        "gemma-4-E4B-it-Q4_0.gguf",
        "ggml-org/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_0.gguf",
        4590807392,
        "Gemma 4 E4B instruction-tuned, Q4_0 (4.6 GB)",
    ),
    entry(
        "gemma-4-12b",
        "gemma-4-12B-it-Q4_0.gguf",
        "ggml-org/gemma-4-12B-it-GGUF/resolve/main/gemma-4-12B-it-Q4_0.gguf",
        7219673216,
        "Gemma 4 12B instruction-tuned, Q4_0 (7.2 GB; the Mac's GPU)",
    ),
    entry(
        "gemma-4-26b-a4b",
        "gemma-4-26B-A4B-it-Q4_0.gguf",
        "ggml-org/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-Q4_0.gguf",
        14618145824,
        "Gemma 4 26B-A4B instruction-tuned (MoE: 8 of 128 experts), Q4_0 (14.6 GB; the Mac)",
    ),
    entry(
        "phi-4-mini",
        "Phi-4-mini-instruct-Q4_K_M.gguf",
        "bartowski/microsoft_Phi-4-mini-instruct-GGUF/resolve/main/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        2491874688,
        "Phi-4-mini 3.8B instruct, Q4_K_M (2.5 GB)",
    ),
    entry(
        "lfm2-1.2b",
        "LFM2-1.2B-Q4_0.gguf",
        "LiquidAI/LFM2-1.2B-GGUF/resolve/main/LFM2-1.2B-Q4_0.gguf",
        695749568,
        "LFM2 1.2B, Q4_0: Liquid's edge model, the pick for the Pi",
    ),
    entry(
        "qwen3.5-0.8b",
        "Qwen3.5-0.8B-Q4_0.gguf",
        "unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_0.gguf",
        507154688,
        "Qwen3.5 0.8B, Q4_0: Gated DeltaNet hybrid",
    ),
    entry(
        "smollm3-3b",
        "SmolLM3-3B-Q4_K_M.gguf",
        "ggml-org/SmolLM3-3B-GGUF/resolve/main/SmolLM3-Q4_K_M.gguf",
        1915305312,
        "SmolLM3 3B, Q4_K_M: Hugging Face's reasoning model (every fourth layer without RoPE)",
    ),
    Entry {
        name: "qwen4-35b-a3b",
        file: "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        url: "ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        bytes: 10948032 + 27989660224 + 4897230240,
        note: "Qwen4 35B-A3B MoE, Q4_K_M in 3 shards (32.9 GB; about 21 GB in memory: a 32 GB Mac)",
        shard_bytes: &QWEN4_SHARDS,
    },
    entry(
        "qwen4-35b-a3b-mtp",
        "mtp-Qwen4-35B-A3B-Q8_0.gguf",
        "ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Q8_0.gguf",
        2006806176,
        "Qwen4 35B-A3B's multi-token prediction head, Q8_0 (2.0 GB): --draft it for faster generation",
    ),
];

/// The entry named `name` (its short name or its file name).
pub fn find(name: &str) -> Option<&'static Entry> {
    CATALOG.iter().find(|e| e.name == name || e.file == name)
}

/// The file name of shard `index` (from 1) of a split model whose first shard is `first`:
/// "-00001-of-" becomes "-0000<index>-of-" (gguf-split's five-digit numbering).
pub fn shard_name(first: &str, index: usize) -> Result<String, String> {
    let Some(at) = first.rfind("-00001-of-") else {
        return Err(format!("'{first}' is not the first shard of a split model"));
    };
    Ok(format!("{}{index:05}{}", &first[..at + 1], &first[at + 6..]))
}

fn file_size(path: &Path) -> Option<u64> {
    fs::metadata(path).ok().map(|m| m.len())
}

/// Downloads one file to `target` (resuming its .part) and checks its size.
fn download(url: &str, target: &Path, bytes: u64, quiet: bool) -> Result<(), String> {
    if file_size(target) == Some(bytes) {
        return Ok(());
    }
    let name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut part = target.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    // The system's curl: follows the redirect to the CDN and resumes a partial file.
    // Arguments go to curl directly, not through a shell.
    let status = Command::new("curl")
        .arg("-fL")
        .arg(if quiet { "-sS" } else { "--progress-bar" })
        .args(["-C", "-", "-o"])
        .arg(&part)
        .arg(format!("{HF}{url}"))
        .status()
        .map_err(|e| format!("could not run curl ({e}); brisk pull needs it"))?;
    if !status.success() {
        let code = status.code().map_or_else(|| "a signal".to_string(), |c| c.to_string());
        return Err(format!(
            "download of {name} failed (curl exit {code}); the partial file is kept for a retry"
        ));
    }
    let got = file_size(&part).unwrap_or(0);
    if got != bytes {
        return Err(format!(
            "downloaded {got} bytes of {name}, expected {bytes}; the published file may have changed"
        ));
    }
    fs::rename(&part, target).map_err(|e| format!("could not rename {}: {e}", part.display()))
}

/// Downloads an entry into `dir` (resuming a partial file; every shard of a
/// split model), verifies the sizes and returns the path (a split model's
/// first shard, which is what the other commands take).
pub fn pull(entry: &Entry, dir: &Path, quiet: bool) -> Result<PathBuf, String> {
    fs::create_dir_all(dir).map_err(|e| format!("could not create {}: {e}", dir.display()))?;
    let target = dir.join(entry.file);
    if entry.shard_bytes.is_empty() {
        download(entry.url, &target, entry.bytes, quiet)?;
        return Ok(target);
    }
    // Each shard: the URL's file name and the local name both carry the shard number.
    let Some(folder) = entry.url.strip_suffix(entry.file) else {
        return Err(format!(
            "catalog entry '{}': its URL does not end in its file",
            entry.name
        ));
    };
    for (i, &bytes) in entry.shard_bytes.iter().enumerate() {
        let name = shard_name(entry.file, i + 1)?;
        if !quiet {
            eprintln!("shard {} of {}: {name}", i + 1, entry.shard_bytes.len());
        }
        download(&format!("{folder}{name}"), &dir.join(&name), bytes, quiet)?;
    }
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_names() {
        let first = "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf";
        assert_eq!(shard_name(first, 1).unwrap(), first);
        assert_eq!(
            shard_name(first, 3).unwrap(),
            "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf"
        );
        assert!(shard_name("model.gguf", 2).is_err());
    }

    #[test]
    fn entries_are_consistent() {
        for e in &CATALOG {
            assert!(e.url.ends_with(e.file) || e.name == "smollm3-3b", "{}", e.name);
            if !e.shard_bytes.is_empty() {
                assert_eq!(e.shard_bytes.iter().sum::<u64>(), e.bytes, "{}", e.name);
            }
            assert_eq!(find(e.name).map(|f| f.file), Some(e.file));
        }
    }
}
