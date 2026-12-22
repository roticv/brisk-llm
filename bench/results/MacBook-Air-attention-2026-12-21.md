# Drafted rounds' attention: small kernel against batched (2026-12-21)

MacBook Air M4 (10-core GPU, 32 GB), caffeinate -dims. One build; "old" runs set BRISK_ATTN_SMALL=1. Small models: `generate <model> --gpu --chat --no-stop --draft lookup -n 200 -f <the Rust repeat prompt>`, 15 s pauses. Glimmer: the 300-token palindrome answer with DFlash-2 (60 s pauses), and 200 tokens after a 4,046-token prompt (a 14 KB excerpt of rust/metal/src/session.rs and a request for a function; 90 s pauses). Columns: model, setting, generation tokens/s.

```
Llama-3.2-1B-Instruct-Q4_K_M old 188.3
Llama-3.2-1B-Instruct-Q4_K_M new 226.4
Llama-3.2-1B-Instruct-Q4_K_M old 174.1
Llama-3.2-1B-Instruct-Q4_K_M new 221.0
Llama-3.2-1B-Instruct-Q4_K_M same
LFM2-1.2B-Q4_K_M old 286.2
LFM2-1.2B-Q4_K_M new 344.4
LFM2-1.2B-Q4_K_M old 299.0
LFM2-1.2B-Q4_K_M new 344.4
LFM2-1.2B-Q4_K_M same
SmolLM2-1.7B-Instruct-Q4_K_M old 106.8
SmolLM2-1.7B-Instruct-Q4_K_M new 204.0
SmolLM2-1.7B-Instruct-Q4_K_M old 106.9
SmolLM2-1.7B-Instruct-Q4_K_M new 198.6
SmolLM2-1.7B-Instruct-Q4_K_M same
Qwen3-1.7B-Q4_K_M old 56.2
Qwen3-1.7B-Q4_K_M new 59.2
Qwen3-1.7B-Q4_K_M old 57.9
Qwen3-1.7B-Q4_K_M new 59.3
Qwen3-1.7B-Q4_K_M same
Phi-4-mini-instruct-Q4_K_M old 73.1
Phi-4-mini-instruct-Q4_K_M new 81.4
Phi-4-mini-instruct-Q4_K_M old 73.1
Phi-4-mini-instruct-Q4_K_M new 81.6
Phi-4-mini-instruct-Q4_K_M same
glimmer-short old 16.0
glimmer-short new 16.9
glimmer-short old 15.9
glimmer-short new 16.9
glimmer-short same
glimmer-4k old 10.8
glimmer-4k new 14.0
glimmer-4k old 9.9
glimmer-4k new 13.5
glimmer-4k same
```

14,721-token prompt (56 KB of the same file), one run each, Glimmer + DFlash-2, 200 tokens: small 8.6, batched 11.2 tokens/s, text identical, 159 of 294 guesses accepted in both.
