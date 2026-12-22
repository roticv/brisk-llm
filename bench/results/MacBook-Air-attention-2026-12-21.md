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

## attention_round against the batched kernel (BRISK_ATTN_NO_ROUND=1), one build

```
depth14 batched load 0.10 s | prompt 4046 tokens, 45.7 tokens/s | generation 200 tokens, 13.8 tokens/s | 51 drafted rounds + 0 plain, 151 of 357 guesses accepted | 10 threads, i8mm kernels
depth14 round load 0.14 s | prompt 4046 tokens, 48.4 tokens/s | generation 200 tokens, 15.2 tokens/s | 51 drafted rounds + 0 plain, 151 of 357 guesses accepted | 10 threads, i8mm kernels
depth14 same
depth56 batched load 0.14 s | prompt 14721 tokens, 40.7 tokens/s | generation 200 tokens, 13.9 tokens/s | 42 drafted rounds + 0 plain, 159 of 294 guesses accepted | 10 threads, i8mm kernels
depth56 round load 0.13 s | prompt 14721 tokens, 39.2 tokens/s | generation 200 tokens, 14.7 tokens/s | 42 drafted rounds + 0 plain, 159 of 294 guesses accepted | 10 threads, i8mm kernels
depth56 same
glimmer 300-token answer: batched 17.3, 17.3; round 17.5, 17.5; text same
lookup, repeat prompt (one run each): LFM2 354.8 / 366.6, SmolLM2 204.2 / 214.9, Qwen3-1.7B 60.3 / 60.7, Qwen2.5-1.5B 213.3 / 239.5, Llama-3.2-3B 99.8 / 104.8, Llama-3.2-1B 224.2 / 236.9; Mistral 7B 4,046-token prompt 17.6 / 19.3; all text same
profile, 14,721 tokens, per drafted round: attention_round 22.9 ms, gate/up 100.0, other projections 79.2, o 13.3, output 9.5, combine 2.5
```

## Prompts: attention_round against the batched kernel (2026-12-21)

One build; batched runs without BRISK_ROUND_PREFILL (the switch while testing, now the default). `generate <model> --gpu --chat -n 16 --no-stop --draft none -f <prompt>`, prompt tokens/s, 8 s pauses.

```
Llama-3.2-1B-Instruct-Q4_K_M repeat: batched 1110.5 round 1204.7 batched 1137.4 round 1168.9 same
Llama-3.2-1B-Instruct-Q4_K_M depth14: batched 845.3 round 1107.7 batched 875.2 round 1148.3 same
Llama-3.2-3B-Instruct-Q4_K_M repeat: batched 434.8 round 445.4 batched 436.5 round 444.2 same
Llama-3.2-3B-Instruct-Q4_K_M depth14: batched 344.1 round 402.3 batched 341.6 round 400.4 same
Mistral-7B-Instruct-v0.3-Q4_K_M repeat: batched 169.7 round 173.2 batched 170.7 round 173.0 same
Mistral-7B-Instruct-v0.3-Q4_K_M depth14: batched 145.9 round 149.6 batched 120.2 round 132.4 same
Qwen3-1.7B-Q4_K_M repeat: batched 789.5 round 806.4 batched 794.0 round 819.3 same
Qwen3-1.7B-Q4_K_M depth14: batched 602.5 round 735.7 batched 617.1 round 739.4 same
LFM2-1.2B-Q4_K_M repeat: batched 1123.6 round 1129.4 batched 1128.5 round 1121.4 same
LFM2-1.2B-Q4_K_M depth14: batched 1045.9 round 1187.9 batched 1044.9 round 1188.2 same
SmolLM2-1.7B-Instruct-Q4_K_M repeat: batched 663.8 round 704.3 batched 675.9 round 711.5 same
SmolLM2-1.7B-Instruct-Q4_K_M depth14: batched 491.7 round 673.2 batched 490.0 round 673.2 same
depth14 batched prompt 4046 tokens, 52.4
depth14 round prompt 4046 tokens, 54.0
depth14 batched prompt 4046 tokens, 51.7
depth14 round prompt 4046 tokens, 53.4
depth14 same
depth56 round prompt 14721 tokens, 48.0
depth56 batched prompt 14721 tokens, 28.0
depth56 same
14721 repeat (batched first, 240 s pauses): batched 28.7, round 31.0
profiled 14721 prefill (GPU s): batched attention_out 50.07, matmul 134.3, gateup 182.2, o 18.88; round attention_round 24.81, matmul 146.6, gateup 195.1, o 21.08
```
