# Benchmark results

Measurements of brisk against llama.cpp (and, for Muse Glimmer, Meta's own engine) on a MacBook Air M4 (10-core GPU, 32 GB, fanless) and a Raspberry Pi 4 (4 GB). Speeds are tokens per second; "prompt / generation" pairs give prompt processing first. Unless a section says otherwise, engines were run alternately with cool-down pauses (the fanless Air throttles otherwise), plugged in, under `caffeinate -dims`, and the figures are medians of 3.

Raw output is in `bench/results/`. Reproduce with `bench/run_brisk_bench.sh`, `bench/run_llama_bench.sh`, `bench/run_mac_sweep.sh` and `cargo run --release -p brisk-kernels --example membw` (in `rust/`); the coding-agent runs with `bench/agent/run.py`.

The first section gives the latest standing per model; the sections after it are the measurements behind it, grouped by model, feature and machine, each dated. Earlier figures in a section are kept as the history of how it got there.

## Contents

- [Where brisk stands](#where-brisk-stands)
- [Large models on the M4](#large-models-on-the-m4): [Qwen4-35B-A3B](#qwen4-35b-a3b-q4_k_m), [Muse Glimmer 1.5](#muse-glimmer-15-30b), [Inkling 2 Mini](#inkling-2-mini-nvfp4), [Gemma 4 26B-A4B](#gemma-4-26b-a4b-q4_0)
- [Features](#features): images, audio, the 8-bit K/V cache, speculative sampling, `serve`, shared kernels
- [Coding agent](#coding-agent)
- [Small models on the M4 (October 2026)](#small-models-on-the-m4-october-2026)
- [Raspberry Pi 4](#raspberry-pi-4)

## Where brisk stands

### Large models on the M4's GPU

Latest figures against llama.cpp Metal; the date and section hold the conditions.

| Model | Measured | Prompt, brisk / llama.cpp | Generation, brisk / llama.cpp | With a drafter, brisk / llama.cpp |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B Q4_K_M | 2026-12-16, 12-18 | ~320 / 343 (497 / 512 tokens) | 25.1 / 24.5; at depth 24,576: 22.6 / 22.8 | prediction head, code answer: 31.0 / 31.1 |
| Muse Glimmer 1.5 30B INT4-Q4_K | 2026-12-19 to 12-21 | 49-53 / 49-50 (512 tokens) | 6.7 / 6.45 (Q4G) | DFlash-2: 17.5 / 12.8 (Q4G, `attention_round`; Meta's engine: 15.4) |
| Inkling 2 Mini NVFP4 | 2026-12-09, 12-16 | 184.9 / 146.5 (532 / 512 tokens) | 20.4 / 16.4; at depth ~4,000: 17.2 / 9.0 | |
| Gemma 4 26B-A4B Q4_0 | 2026-12-17 | 356 / 394-402 | 33.0-33.8 / 35.6-35.8 | |

(Inkling's llama.cpp figures are from 2026-12-09 and its brisk prompt figure from the 2026-12-16 kernel work; the others were measured alternately.)

### Large models on the M4's CPU

| Model | Threads | Prompt, brisk / llama.cpp | Generation, brisk / llama.cpp | Measured |
|---|---:|---:|---:|---|
| Qwen4-35B-A3B Q4_K_M | 4 | 56.9 / 66.9 | 17.7 / 11.3 | 2026-12-08 |
| Qwen4-35B-A3B Q4_K_M | 10 | 89.0 / 72.9 | 21.7 / 7.2 | 2026-12-08 |
| Inkling 2 Mini NVFP4 | 4 | 36.8 / 25.4 | 14.5 / 12.9 | 2026-12-09 |
| Inkling 2 Mini NVFP4 | 10 | 60.9 / 40.8 | 19.3 / 12.4 | 2026-12-09 |
| Gemma 4 26B-A4B Q4_0 | 10 | 154-163 / 128-130 | 31-32 / 26-28 | 2026-12-17 |

### Small models on the M4 (2026-10-26)

Every family brisk runs, against llama.cpp `8216c84` on the same files; prompt (~500 tokens) / generation.

The first seven rows are one sweep (`bench/run_mac_sweep.sh`, single runs with `--warmup`, llama-bench alongside) taken on battery power, which held both engines about 10% below the plugged-in figures elsewhere in this file; the rows below the line are the plugged-in measurements of 23-24 October (the Phase 7 and Gemma sections), after the same kernels. Mistral 7B is omitted: its llama-bench CPU run did not finish.

| File | brisk CPU 4t | llama.cpp CPU 4t | brisk GPU | llama.cpp Metal |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q4_0 | 818 / 169 | 935 / 172 | 2453 / 157 | 2665 / 174 |
| Qwen3-1.7B pure Q4_0 | 337 / 69 | 298 / 71 | 880 / 79 | 944 / 81 |
| Qwen3-1.7B Q4_K_M | 266 / 60 | 206 / 61 | 884 / 73 | 882 / 74 |
| Qwen2.5-1.5B Q4_K_M | 278 / 67 | 218 / 69 | 943 / 78 | 959 / 81 |
| DeepSeek-R1-Distill-Qwen 1.5B Q4_K_M | 277 / 63 | 257 / 62 | 935 / 85 | 953 / 78 |
| Llama-3.2-1B Q4_K_M | 374 / 83 | 383 / 85 | 1263 / 101 | 1314 / 98 |
| Llama-3.2-3B Q4_K_M | 106 / 33 | 118 / 33 | 415 / 40 | 420 / 40 |
| SmolLM2-1.7B Q4_K_M | 207 / 62 | 199 / 63 | 759 / 84 | 816 / 82 |
| Gemma-3-1B pure Q4_0 | 657 / 124 | 684 / 117 | 1814 / 128 | 1924 / 127 |
| Gemma-3-1B Q4_K_M | 408-482 / 81 | 596 / 73 | 1620-1673 / 74-83 | 1763 / 97 |
| Gemma-4-E2B Q4_0 | 194 / 43 | 182 / 42 | 620 / 57 | 719 / 55 |
| Phi-4-mini Q4_K_M | 93 / 28 | 89 / 29 | 401 / 35-36 | 398 / 36 |
| LFM2-1.2B Q4_0 | 405 / 100 | 462 / 100 | 1283 / 128 | 1372 / 128 |
| BitNet 2B4T TQ2_0 | — / 102 (10 threads) | — / 55 (10 threads) | 634 / 93 | 655 / 84 |

Reading: generation is at the memory-bandwidth ceiling for both engines on both backends, so the two are within a few percent either way (brisk ahead on the K-quant files on the GPU since the Q4_K gemv rewrite, on BitNet by 11% on the GPU and 2x on the CPU, behind by 10% on Qwen3-0.6B's GPU generation and on the Q4_K_M Gemma 3, whose Q5_0/Q8_0 tensors have no tuned GPU gemv). Prompt processing on the GPU is 3-9% behind llama.cpp's tile on the small models and level on the rest; on the CPU at 4 threads brisk is 10-30% ahead on the K-quant files, level on Llama and Phi, and 6-12% behind on the Q4_0 and LFM2 files.

### Raspberry Pi 4

Every family brisk runs, 4 threads, 2026-11-04 (the first table taken without thermal throttling): prompt processing 1.2-1.7x llama.cpp on every file, generation level (both at the memory-bandwidth ceiling). The table is in [Raspberry Pi 4](#pi-all-families-2026-11-04-steady-state-after-the-heat-sink).

### Coding agent (`brisk agent`)

The five harder tasks in `bench/agent/tasks`, seed 1, each model at its publisher's sampling; details in [Coding agent](#coding-agent).

| Task | Qwen4 + prediction head | Inkling 2 Mini | Gemma 4 26B-A4B, thinking on | Muse Glimmer 1.5, high effort + DFlash-2 |
|---|---|---|---|---|
| cache-bugs | pass (189 s) | pass (429 s) | pass (975 s) | pass (1,755 s) |
| calc-spec | pass (665 s; 526 s with the reasoning budget) | fail | pass after the agent fixes (1,147 s) | pass (2,376 s) |
| rust-intervals | pass (1,173 s) | pass (1,711 s, context full) | pass (607 s) | pass (1,760 s) |
| crash-trace | pass (183 s) | pass (407 s) | fail | pass (882 s) |
| close-pairs | pass after the task text was clarified (721 s with the budget) | pass with the reasoning budget (1,767 s) | pass (723 s) | pass (4,718 s) |
| passed | 5/5 | 4/5 | 4/5 | 5/5, all at the first attempt |
| generation, tokens/s | 20.9 | 16.1 | 27-33 | 4.5-7.1 |

## Large models on the M4

### Qwen4-35B-A3B Q4_K_M

#### CPU (2026-12-05)

brisk `54370a9` (`bench/run_brisk_bench.sh`, medians of 3) against llama.cpp `230c2d5d` (llama-bench, means of 3), 20 s cool-down between runs, plugged in, machine otherwise idle. brisk has no GPU path for this model yet.

| Engine | Threads | Prompt (512) | Generation (128) |
|---|---:|---:|---:|
| brisk CPU | 4 | 53.2 | 14.3 |
| llama.cpp CPU | 4 | 71.5 ± 3.7 | 11.5 ± 0.3 |
| brisk CPU | 10 | 80.2 | 20.6 |
| llama.cpp CPU | 10 | 86.3 ± 1.7 | 8.7 ± 1.9 |
| llama.cpp Metal | 4 | 315.5 ± 1.3 | 24.3 ± 0.0 |
| llama.cpp Metal | 10 | 306.5 ± 5.8 | 23.7 ± 0.2 |

Reading: brisk generates 24% faster than llama.cpp's CPU path at 4 threads and leads by more at 10, where llama.cpp's run-to-run spread was wide and its rate fell below its own 4-thread figure; brisk at 10 threads reaches 85% of llama.cpp's Metal generation. Prompt processing is 26% behind at 4 threads and 7% at 10: each expert sees only the few batch tokens routed to it, so the grouped expert matmuls run in small tiles. The generation ceiling from 3.2 GB read per token is about 37 tokens/s.

#### GPU (2026-12-05)

brisk `c50f1d3` (medians of 3) against llama.cpp `230c2d5d` Metal (llama-bench, means of 3), 20-45 s cool-downs, the whole run under `caffeinate -dims` (an earlier attempt without it, with apps open, gave runs of 5 tokens/s and a 1,024 s llama.cpp run: on this 32 GB machine the model needs the memory, and sleep stops the clock's subject but not the clock). The prediction head is ggml-org's `mtp-Qwen4-35B-A3B-Q8_0.gguf`; the code answer is the chat prompt "Write a Python function that checks whether a string is a palindrome, then rewrite it to ignore case and spaces.", reasoning off, 160 tokens. Raw: `bench/results/MacBook-Air-qwen4-gpu-c50f1d3.md`.

| | brisk | llama.cpp |
|---|---:|---:|
| Prompt, 497 / 512 tokens | 296.5 | 300.1 ± 7.2 |
| Generation, 128 tokens | 20.8 | 23.4 ± 0.1 |
| Prompt, 4,872 / 4,096 tokens | 231.3 | 205.1 ± 25.4 |
| Generation at depth 4,872 / 4,096 (64 tokens) | 17.4 | 20.1 ± 0.2 |
| Code answer, no draft | 20.8 | |
| Code answer, prediction head | 27.0 (1 guess a round, ~94% accepted) | 29.6 (`llama-speculative-simple`, 3 guesses a round, 57% accepted) |
| Generation from "Once", prediction head | 23.4 | |

Reading:

- Prompt processing is level at 512 tokens and ahead at long context (attention past 2,048 positions masks rather than gathers in both).
- Generation is 11% behind without a draft and 13% behind at depth: the gap the roadmap's mixer-fusion and expert-grouping items address.
- With the prediction head brisk gains 30% on the code answer, llama.cpp a little more: its verification of four tokens costs less than brisk's (brisk's experts are still read per token: two tokens route to up to 16 experts), so it can afford three guesses where brisk is best at one.

Faster one-token gemvs (2026-12-06, on top of `f3297ee`; brisk only, medians of 3, `caffeinate -dims`, Chrome using about half a core throughout):

- Generation 20.8 to 22.7 tokens/s; at depth 4,872 17.4 to 19.5 (2 runs); the code answer with the head 27.0 to 29.3; the 497-token prompt 294.4 (unchanged within noise).
- From:
  - short-row gemvs (`matmul_short`: 256- and 512-column rows, a lane per row sub-block; the mixers' up and the experts' down projections);
  - routing that writes the expert assignments directly for a few tokens (no sort or gather);
  - the columns of few-row gemvs split over four simdgroups;
  - the mixers' down and inject in one dispatch.
- llama.cpp was not re-run. Against its figures above: generation is 3% behind (was 11%), 3% behind at depth (was 13%), the head 1% behind (was 9%).

#### CPU and GPU re-measured (2026-12-08)

brisk `a74877c` (before) and the working tree after it (after) against llama.cpp `230c2d5d`, all three alternating in each round, medians of 3 (the head's prompts: 5), 20 s pauses, `caffeinate -dims`, Chrome open (about 0.4 of a core). Raw: `bench/results/MacBook-Air-qwen4-2026-12-08.md` (every comparison of the day, including the experiments in the roadmap's Qwen4 entry).

- Depth is now 4,096 for both (a 4,098-token prefix of `bench/long4872.txt` for brisk; llama-bench `-d 4096` fills its cache with 4,096 random tokens and generates after them).
- The head's prompts: the code answer as before (160 tokens), "Once" (128, plain text), and the chat prompts "请介绍一下中国的长城的历史。" and "Расскажите кратко об истории России." (128).
- llama.cpp's CPU runs use `-nopo 1`: by default llama-bench offloads large-batch operations to the GPU even with `-ngl 0`.

| | brisk before | brisk after | llama.cpp |
|---|---:|---:|---:|
| GPU prompt, 497 / 512 tokens | 288.7 | 288.6 | 314.0 |
| GPU generation, 128 tokens | 22.5 | 22.5 | 23.6 |
| GPU generation at depth 4,096, 64 tokens | 19.5 | 20.9 | 23.1 |
| GPU code answer, prediction head | 28.8 (1 guess a round) | 29.8 | 30.3 (3 a round, 57% accepted) |
| GPU "Once", prediction head | 24.7 | 26.3 | 21.0 (3 a round, 31% accepted) |
| GPU Chinese answer, prediction head (medians of 5) | 26.5 | 27.6 | |
| GPU Russian answer, prediction head (medians of 5) | 27.2 | 27.8 | |
| CPU prompt, 4 threads | 45.8 | 56.9 | 66.9 |
| CPU prompt, 10 threads | 75.0 | 89.0 | 72.9 |
| CPU generation, 4 threads (warm cache) | 16.4 | 17.7 | 11.3 |
| CPU generation, 10 threads (warm cache) | 19.9 | 21.7 | 7.2 |

Reading:

- **CPU prompt:** gained 19-24% from an i8mm kernel for the experts' Q4_K rows as stored (bit-identical to the dot-product kernel it replaces): 15% behind llama.cpp at 4 threads (was 26-38%), 22% ahead at 10.
- **CPU generation:** gained 8-9% from reading the BF16 mixers as BF16 instead of a widened float copy (also bit-identical; 0.35 GB less memory).
- **GPU generation at depth:** gained 7% from scoring the sparse-attention blocks in many threadgroups and skipping the hidden positions' keys and values (bit-identical).
- **Prediction head:** 3-6% from scoring only the first 131,072 token ids while the generated text stays among them, and from taking the first token from the prompt's logits.
- **Unchanged:** one-token generation and the prompt did not move: llama.cpp leads by 5% and 9%.
- **How the CPU generation numbers were taken:** without llama.cpp runs in between. Its CPU path copies the experts into 18 GB of repacked memory, which evicts brisk's mapped experts; a brisk run right after one measured 8.3 tokens/s, paging them back from disk.
- **llama.cpp's own CPU figures** varied by 20-40% with the machine's temperature (83 at 4 threads in a cool morning run with op offload, 58-62 later).

#### GPU re-measured, and the prompt's time by section (2026-12-16)

brisk `517cd72` against llama.cpp `230c2d5d` (the 2026-12-08 baseline) and `e31e6819` (master, 2026-12-16), all three alternating in each round, medians of 3, 20 s pauses, `caffeinate -dims`; the items and prompts as on 2026-12-08 (brisk's plain runs with `--draft none`, as the head is now the default). Raw: `bench/results/MacBook-Air-qwen4-2026-12-16.md`.

| | brisk | llama.cpp `230c2d5d` | llama.cpp `e31e6819` | brisk on 2026-12-08 |
|---|---:|---:|---:|---:|
| GPU prompt, 497 / 512 tokens | 295.6 | 320.3 | 343.3 | 288.6 |
| GPU generation, 128 tokens | 25.1 | 24.8 | 24.5 | 22.5 |
| GPU generation at depth 4,096, 64 tokens | 23.1 | 24.1 | 24.0 | 20.9 |
| GPU code answer, prediction head | 31.0 (1 guess a round, 93% accepted) | 31.2 | 31.1 (3 a round, 57%) | 29.8 |
| GPU "Once", prediction head | 27.2 | 22.1 | 22.2 (3 a round, 31%) | 26.3 |

Reading:

- One-token generation, 5% behind on 2026-12-08, is now level or slightly ahead (the single-token Q8_0 gemv, 2026-12-16).
- The depth gap is 4%, from 10-13% (llama-bench fills its cache with random tokens, so its sparse attention selects other blocks than brisk's on real text).
- With the prediction head brisk is level on code and 23% ahead on prose.
- Prompt processing is now the gap: 8% behind the old build, 14% behind master, which gained 7% this month (its Metal changes include a direct matrix-multiply path for F16/BF16 weights and fusion fixes). llama.cpp master's qwen4exp gathers the sparse-attention selection as K/V row lists only on CPU and CUDA; Metal keeps the mask.

Then the prompt's GPU time by section (497 tokens, `BRISK_GPU_PROFILE`):

| Section | Seconds |
|---|---:|
| the experts | 0.69 |
| the dense Q8_0 projections (about 2.7 TFLOPS; llama.cpp's Q8_0 `mul_mm` on the same shapes in its `test-backend-ops`: 2.2-2.3) | 0.50 |
| the mixers | 0.28 |
| attention and DeltaNet | 0.13 |
| the shared expert | 0.07 |
| routing | 0.06 |

**The experts' grouping.** llama.cpp's `mul_mm_id` on Qwen4's expert shapes (256 x Q4_K, 8 used, 512 tokens, uniform random routing) runs at 1.73-1.80 TFLOPS, 0.58 s for a prompt; brisk's dense Q4_K tile reaches 3.0 TFLOPS on large shapes, so the difference was the grouping: an expert sees about 16 of the batch's tokens, and the 32-token grouped tile multiplied all of it.

- As `mul_mm_id` does, a tile whose tokens fit in its first half now multiplies only that half (two paths with fixed loop bounds).
- Tried: a per-8-token-block test inside the loops measured 5% slower than none, and a third path for 8 tokens or fewer added nothing measurable.
- The prompt logits are bit-identical (Qwen4, Inkling).
- The experts 0.69 to 0.62 s; prompt, alternating, medians of 3: Qwen4 282.5 to 302.7 tokens/s, Inkling 157.6 to 171.0.

**The mixers** (0.28 s over Qwen4's 81, 497 tokens), by step:

| Step | Seconds |
|---|---:|
| the down projection (256 rows of 8,192 columns: 32 tiles, about 2.0 TFLOPS; the same tile on 320 rows takes the same time) | 0.088 |
| the norm | 0.062 |
| the up projection | 0.067 |
| the 4 inject rows (each token's 8,192-wide input read through the one-token gemv, 32 MB a mixer, for 16 M multiply-adds) | 0.032 |
| the merge | 0.031 |

- The file stores down and inject as one tensor (`hc_*_down_inject`, 260 rows). A batch now multiplies them as one tile dispatch, the inject rows a fifth, partial row tile:
  - the tile kernel takes rows that are not a multiple of 64: it reads the last row again for the rows past the matrix, writes only the real ones, and stores rows from `split` on to a second buffer;
  - the BF16 mixers are quantised into one buffer at load.
- The inject now takes the tile's half-precision input instead of the gemv's float one. The prompt logits move by as much as a summation order does on this model (cosine 0.9964, the same top token; perplexity on prompt512 1.4856 to 1.4877, llama.cpp 1.4853); every other model's logits are bit-identical, and greedy output with the prediction head is still the plain greedy output.
- Prompt, alternating, medians of 3: 301.5 to 307.1 tokens/s.
- Keeping the norm's values in registers between its sum and its output (instead of a second read) changed nothing measurable.

**llama.cpp's own per-operation GPU time** on the same prompt (a local patch to its Metal backend: each fusion group in a command buffer of its own, timed by the GPU, as brisk's `BRISK_GPU_PROFILE`), 512 tokens, 1.59 s in all, against brisk's sections (llama.cpp scaled to 497 tokens):

| Section | llama.cpp | brisk |
|---|---:|---:|
| the experts | 0.55 | 0.61 |
| routing | about 0.015 | 0.06 |
| the dense projections | 0.335 | 0.37-0.39 |
| the shared expert | 0.05 | 0.07 |
| the output projections | 0.116 | 0.12-0.13 |
| the mixers (about level; llama.cpp's norm, 0.031, is half brisk's) | 0.24 | 0.26 |
| attention with DeltaNet | 0.19 | 0.14 |

(A narrower 32-token tile for matrices of few rows, as llama.cpp's 64 x 32 tile, measured no faster.)

**Routing.**

- Before: `moe_group` sorted a batch's 4,000 assignments by expert in one threadgroup (0.022 s), and `moe_gather` copied each assignment's input row (0.022 s; 50 MB a layer).
- Now `moe_count` and `moe_place` take a threadgroup per expert (the same order: by expert, then assignment), and the grouped tile reads each assignment's input in place, as row `rows_of[t]` of the token rows (as ggml's `mul_mm_id` does), so there is no gather; the half copy of the gathered rows is gone (16 MB on Qwen4).
- Bit-identical (prompt logits and generation, Qwen4 and Inkling); routing 0.061 to 0.016 s.
- Prompt, alternating, medians of 3: Qwen4 306.0 to 316.0 tokens/s; Inkling 172.2 to 177.0 (3 runs each, alternating).

**The experts by matrix** (497 tokens): gate 0.200 s, up 0.202, down 0.207, each 13-15% over llama.cpp's (0.175, 0.174, 0.177 scaled).

- A benchmark of the grouped tile on llama.cpp's `test-backend-ops` setup (`brisk-metal`'s `grouped_bench` example: 256 Q4_K experts, 8 used, 512 tokens, uniform random routing) gave 5.49 ms for gate/up and 5.69 for down, against `mul_mm_id`'s 4.78 and 4.95 (brisk's dense Q4_K tile is the faster one: 3.0 TFLOPS against llama.cpp's 1.49 on 4096 x 2048 x 512).
- Three changes, each measured:
  1. each simdgroup takes 32 rows x 16 tokens (as `mul_mm_id`), so the two whose tokens are all past the tile's last skip their multiplies (5.49 to 5.36 ms);
  2. the grouped tile loads each step's values in the step rather than prefetching the next (5.19);
  3. 4 neighbouring threads read a token's 32 input columns together, where 32 had each read a different token's (5.11 and 5.29).
- Tiles along the grid's x (as ggml) and a 32-token dense tile changed nothing.
- Replacing the weight reads and dequantisation with constants left 4.45 ms: what is left of the gap lies in the rest of the tile.
- Bit-identical (Qwen4, Inkling, Gemma 4 E4B, Qwen3.5). Prompt, alternating, medians of 3: Qwen4 314.7 to 323.3 tokens/s, Inkling 177.0 to 184.9.

**The dense projections by matrix:** the DeltaNet q|k|v|z projection 0.267 s (llama.cpp's `linear_attn_qkvz` 0.2785), the attention projections 0.069 (0.062), and the DeltaNet alpha and beta rows 0.026 against llama.cpp's 0.003.

- The alpha and beta rows, 32 each, took the one-token gemv over the batch, each token's 2,048-wide input read again (as the mixers' inject did).
- The file stores them as one tensor (`ssm_beta_alpha`, 64 rows): a batch now multiplies them in one tile dispatch, alpha's rows stored to their own buffer (`split`), the BF16 rows quantised into one buffer at load.
- They now take the tile's half-precision input: the prompt logits move (cosine 0.9954, the same top token) and perplexity on prompt512 1.4877 to 1.4889 but on the 4,872-token text 4.4041 to 4.3876 (llama.cpp 4.3983): rounding, not a loss. Qwen3.5 (separate alpha and beta) bit-identical, generation unchanged.
- Prompt, alternating, medians of 3: 315.9 to 319.7 tokens/s.

**The mixers' norm** (0.062 s in the profile, 0.031 in llama.cpp's) turned out to be mostly the profiler's own per-section wait: dispatching it twice costs 0.02 s a prompt (320.9 to 317.0 tokens/s), and float4 loads or a simdgroup per row changed nothing.

The profiles' small sections are inflated on both sides, so their differences overstate the gaps. What is left against llama.cpp master is about 0.1 s of a 1.55 s prompt (320 against 343 tokens/s).

#### Generation at agent depths (2026-12-18)

The agent works at 10,000-25,000 tokens of context, so generation was measured there: brisk against llama.cpp `e31e6819` on the same real text (brisk's sources cut to 16,383 and 24,576 tokens; `llama-completion`, as `llama-bench -d` fills the cache with random tokens, which changes what Qwen4's sparse attention selects), 64 tokens, alternating, `caffeinate -dims`, 120 s cool-downs (a first run with 20 s pauses throttled the Air: the same item varied 15-19). Raw: `bench/results/MacBook-Air-qwen4-depth-2026-12-18.md`.

| tokens/s | brisk before | brisk after | llama.cpp |
|---|---:|---:|---:|
| depth 24,576 | 18.3 (5 runs) | 22.6 (4) | 22.8 (4; 22.7 in the earlier 5) |
| depth 16,384 | | 22.9 (4) | 23.6 (4) |

brisk lost 11 ms a token more than llama.cpp at 24k, in three parts that grew with the context though Qwen4's sparse layers read only 2,048 positions (512 blocks of 4):

| Part | Before | Now |
|---|---|---|
| the one-token attention | a split per 128 positions (192 at 24k), each checking the selection position by position; the merge read all of their partials | `qsa_list` writes each token's kept blocks in order, and the attention walks that list and the incomplete block (17 splits at any depth) |
| the indexer | one thread scored each block summary, reading 128 floats in turn | a simdgroup scores each block |
| the selection | re-read its scores from memory on each of its 33 passes past 4,096 blocks | holds 8,192 blocks' scores in registers |

- Greedy text unchanged at depths 512, 4,382 and 24,576, with the prediction head (1 and 3 guesses) and with `--kv q8`.
- At 24k, old / new: plain 18.5 / 22.4, head 21.9 / 25.8, 3 guesses 17.8 / 21.4, q8 17.9 / 21.4. Prompt speed unchanged.
- Left: the prompt at depth (brisk 24,576 tokens at about 190 tokens/s; llama.cpp's runs took 25-30 s less).

### Muse Glimmer 1.5 30B

Meta's INT4-Q4_K files: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15.7 GB) and its DFlash-2 drafter `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.9 GB). The Q4_K file holds the model's trained INT4 weights (asymmetric, group size 256) exactly: every super-block has sub-scale 1 and one sub-minimum, the zero point.

#### Correctness (2026-12-19)

Against llama.cpp master (`e922afc6`):

- `tests/compare_logits.py`'s 8 prompts: the prompt ids and top tokens match (logits within 1.04, mean 0.08-0.19).
- Perplexity on prompt512: brisk CPU 1.3828, GPU 1.3852, llama.cpp 1.3844.
- `tests/compare_chat.py`'s requests render as llama.cpp's Jinja does.
- With the drafter, greedy output is exactly plain greedy decoding's, and the guesses accepted are llama.cpp's (221 of 560 against its 221 of 555 on the answer below).

#### Speed against llama.cpp and Meta's engine (2026-12-19)

A 300-token greedy answer to a coding question (the chat template's default effort), brisk and llama.cpp alternating, 60 s cool-downs, medians of 3 (raw: `bench/results/MacBook-Air-glimmer-2026-12-19.md`). Meta's `muse-inference` 0.1.0rc5 (its own Metal build of the INT4 model, `metal-int4-text`) through its server, the same message, the prompt cached, 3 runs.

| Run | brisk plain | llama.cpp plain | brisk + DFlash-2 (7 guesses a round) | llama.cpp + DFlash-2 |
|---|---:|---:|---:|---:|
| first | 5.6 | 6.0 | 8.9 | 11.5 |
| after the Q4_K 8-token tile (below) | 6.0 | 6.6 | 13.1 | 12.8 |
| after the one-token Q4_K gemv (below) | 6.2 | 6.45 | | |
| after the 8-token tile in MLX's design (2026-12-20, below; brisk only, the previous build 13.6-13.7 alongside) | | | 15.4-15.5 | |

Meta's engine: 6.3 plain, 15.4 with its drafter. In the first run the drafter took brisk 1.6x, llama.cpp 1.9x, Meta's engine 2.5x. Prompt processing, 512 tokens (2026-12-18): brisk 49-53, llama.cpp 49-50. The Air ran faster in the later runs than in the first (llama.cpp with the drafter 11.5, then 12.8, unchanged), so compare within a row. In `brisk agent` (glimmer-low, sampled), `fix-wordfreq` took 128 s with the drafter against 251 s without.

#### A drafted round

In the first run a round (3.8 tokens) was the target's 8-token verification (0.29 s measured alone, as llama.cpp's; a token alone 0.15 s), the drafter's block (about 45 ms), its injection (5 ms) and the selector's walk on the CPU (3-8 ms). The verification took 2.05 s on the multi-token gemv, 0.52 s on the 32-token grouped tile, 0.33 s on an 8-token tile (`matmul_mm8`) and 0.29 s once its simdgroups stopped sharing barriers; kernels after llama.cpp's `mul_mv_ext` (a straight port included) measured 0.88-1.15 s.

Timed inside generation (80 rounds of the answer above):

| Per round | Before the Q4_K tile | After |
|---|---:|---:|
| verification | 337 ms (GPU 324 ms, 310 of them in the matrix multiplies) | 247 ms |
| drafter's block | 46 ms | 35 ms (it uses the tile too) |
| selector | 3 ms | 3 ms |

Fewer guesses a round did not help, before the tile: 3 guesses 8.0-8.1 tokens/s, 4 8.7-9.0, 5 9.0-9.3, 6 9.8-9.9, 7 9.4-9.7. The 8-token tile read Q4_K weights at 30-60 GB/s against about 100 for a single token's gemv, at about the same time for 1, 4 or 8 tokens.

#### The Q4_K 8-token tile (2026-12-19)

(Replaced on 2026-12-20 by a kernel in MLX's design: see below.)

`matmul_mm8_q4k` loads a row's half of a whole 256-column super-block in a few wide reads and fetches the next while multiplying, stages 64 columns of weights per synchronisation, and reads the tokens' activations as matrices from device memory. Its outputs are identical to `matmul_mm8`'s; `metal/tests/matmul.rs` checks both against a float reference.

`metal/examples/mm8_bench.rs` on Glimmer's shapes, 8 tokens:

| Matrix | `matmul_mm8` | `matmul_mm8_q4k` |
|---|---:|---:|
| gate / up, 19968 x 6656 | 1.35 ms | 0.99 ms |
| down, 6656 x 19968 | 1.52 ms | 1.07 ms |
| q, 4096 x 6656 | 0.35 ms | 0.24 ms |
| output, 202048 x 6656 | 12.7 ms | 9.8 ms |

The 300-token answer with the drafter, identical text and guesses: 9.6-9.7 tokens/s before, 13.2 after (alternating, 75 s cool-downs).

#### Meta's engine, and the 8-token tile in MLX's design (2026-12-20)

Meta's Mac engine is an ExecuTorch program on Apple's MLX (`metal-int4-text/model.pte`: `MLXBackend`, the weights repacked as MLX's 4-bit codes, scales and biases); its worker carries MLX's Metal source, small-batch kernels included (`affine_qmv_wide`, `affine_qmv_mma`). For an 8-token product on an M4, MLX takes `qmv_mma` with 4 simdgroups and 16 rows a threadgroup. Stock MLX 0.33 against brisk's 8-token Q4_K tile on Glimmer's shapes:

| 8 tokens | brisk `matmul_mm8_q4k` (staged) | MLX, groups of 128 |
|---|---:|---:|
| gate / up, 19968 x 6656 | 0.96 ms (78 GB/s) | 0.82 ms |
| down, 6656 x 19968 | 1.03 ms (73 GB/s) | 0.86 ms |
| q, 4096 x 6656 | 0.24 ms | 0.17 ms |

The drafted round's profile (`BRISK_GPU_PROFILE`) put about 200 ms of its ~284 ms in these products, about 50 ms more than at MLX's speed: most of the gap to Meta's engine. Meta's engine also took 2-10% more tokens a round (counted from its streamed bursts), which this does not explain.

`matmul_mm8_q4k` is now `qmv_mma`'s design on Q4_K rows as stored:

- No threadgroup staging: each lane builds its own elements of 8 x 8 products from words it reads itself. In a 128-column step, fragment column c stands for column 16 c + f at sub-step f, so a lane's 32 weights are one 32-column sub-block (the low or high nibbles of its group's 32 bytes, with that sub-block's scale and minimum).
- Four simdgroups take alternate steps and add their sums at the end; 32 rows a threadgroup.
- Every inner loop must unroll fully: with the register arrays indexed, the same kernel ran at about 57 GB/s. Forcing the unroll on the staged tile changed nothing.

| 8 tokens (`mm8_bench`) | staged | MLX's design |
|---|---:|---:|
| gate / up | 0.96 ms | 0.85 ms (88 GB/s) |
| down | 1.03 ms | 0.87 ms |
| q | 0.24 ms | 0.19 ms |
| output, 202048 x 6656 | 9.3 ms | 8.4 ms |

The 300-token answer with the drafter, alternating with the previous build, 60 s pauses: 13.7, 13.7, 13.6 before, 15.5, 15.5, 15.4 after, the text byte-identical and the guesses the same (221 of 560). Only Glimmer and its drafter take this tile.

Meta's GGUF has sub-scale 1 and one minimum in every super-block of all 418 Q4_K tensors (108.8 million), so its weights repack exactly into 134 bytes per 256 against 144: done since, below.

#### Q4G: Meta's Q4_K repacked at load (2026-12-21)

The one-token gemv was already at the memory's speed: an MLX-style variant sharing each lane's activations among 2, 4 or 8 rows a simdgroup (`build/proto-q4k1/`) ran level with `matmul_k`, 15-20% slower and about 30% slower; under `caffeinate` `matmul_k` reads 100-107 GB/s on every Glimmer shape, and MLX's one-token kernel is no faster per byte. Plain decoding ran at 95 GB/s over the 14.9 GB a token reads, the profiled kernels summing to the token's time. So the remaining lever was bytes.

A Q4_K matrix whose every super-block has one scale and one minimum (with d times the scale a half) is now repacked when the session loads it, its weights exact (`metal/src/q4g.rs`): per row, the 128 code bytes of each super-block as Q4_K holds them, then a float bias per super-block (-dmin times the minimum), then a half scale, padded to 16 bytes. 134 bytes per 256 weights, 7% fewer. The session takes it when the output projection's first row qualifies (Muse Glimmer; no stock Q4_K_M file); `BRISK_NO_Q4G` keeps Q4_K. Embedding tables stay as they are. The file is then wrapped a tensor at a time rather than whole, so the GPU keeps only the copies resident (13.9 GB).

- One token: `matmul_k`'s Q4_K lanes with one scale and the bias times the activations' sum (function constant 9 compiles the Q4G-only form). Codes in column order were slower here (6.5 against 6.7).
- The 8-token tile (`matmul_mm8_q4g`): each lane's 32 weights are one 16-byte load, the low and high nibbles of bytes b and b + 2 paired so one shift and mask give a fragment's two elements, its activations permuted to match. Gate/up 0.78-0.83 ms against 0.86-0.92 on Q4_K, down 0.81-0.85 against 0.89-0.92 (`mm8_bench`).
- The tiles read it through `subblock_half16`, which gives the same halves as Q4_K's (the bias is dmin times the minimum exactly).
- Loading repacks about 13.6 GB on the cores: about 2 s more with the file cached.

The 300-token answer, Q4G and Q4_K alternating in one build (`BRISK_NO_Q4G`), 60 s pauses, medians of 3 (raw: `bench/results/MacBook-Air-glimmer-q4g-2026-12-21.md`):

| | Q4_K | Q4G |
|---|---:|---:|
| plain | 6.2 | 6.7 |
| with DFlash-2 | 14.5 | 15.6 |
| prompt, 174 tokens | 46.6-48.7 | 48.7-48.9 |

The text byte-identical in both, the guesses the same (221 of 560). Q4_K ran below its 15.5 of 12-20 throughout these runs (the previous build alongside gave the same 14.6), so compare within the table. Q4_K_M files (Llama 3.2 1B, Qwen3 1.7B) take the Q4_K path as before: the same text and speed.

#### The one-token Q4_K gemv (2026-12-19)

Glimmer's single-token multiplies already ran llama.cpp's Q4_K algorithm (`matmul_k`, after `mul_mv_q4_K`) at 93-98 GB/s, against 100-104 for a straight port of llama.cpp's kernel on the same shapes (`metal/examples/glimmer_gemv.rs`, the weights cold). `matmul_k` serves every K-quant format and up to 8 tokens, so it carries 8 sums a row and the other formats' path. Compiled for one token of Q4_K (function constant 8, taken when every matrix of a one-token dispatch is Q4_K): gate/up 101 GB/s, down 101, q 103, k 57 (from 31-48).

- Generation, 200 tokens, alternating, 60 s cool-downs: 6.3, 6.3, 6.3 before; 6.5, 6.4, 6.4 after; the text identical.
- Against llama.cpp (the 300-token benchmark, medians of 3): brisk 6.2, llama.cpp 6.45.
- Qwen4 unchanged (128 tokens greedy: identical text, 23.4 against 23.2-23.6).
- A concurrent encoder with a barrier before every dispatch measured as the serial one (6.3), and without any barriers (wrong output, a bound) 5.9-6.6: the kernels' sum (about 154 ms a token from the standalone times) is the token's time, so little is lost between dispatches.

#### Sliding-window ring (2026-12-19)

On the GPU each of the 39 sliding layers' K/V caches holds the window and a batch (2,560 positions, position p at row p mod 2,560) instead of the context, and the attention kernels skip the positions before a batch's window start (any sliding model, Gemma's included). The GPU cache at 32,768 tokens: 0.50 GB against 1.62 GB (the session 16.06 GB against 17.19 GB). A rollback further back than the rings hold (the window before it overwritten) starts the session over, as recurrent models do and as llama.cpp's sliding-window cache does; the server and the agent then evaluate the prompt again.

Checks against the build before:

- GPU perplexity on README.md (9,204 tokens, the ring wrapping 3.6 times): 4.8874 against 4.8873.
- Greedy generation after a 4,795-token prompt: identical, plain and with the drafter.
- Gemma 3 1B (window 512, no ring): perplexity 27.9199 against 27.9205, generation identical.
- `serve` (context 8,192) with a prompt, another sharing its first 2,000 tokens (rolled back too far: started over, 67 s), the first again (2,000 kept), and one sharing all 4,795 (kept: 7.3 s against 128 s fresh): all four answers identical to a fresh server's.

Speed, alternating, 90 s cool-downs, before / after:

| | Before | After |
|---|---|---|
| prompt, 4,795 tokens | 47.1, 47.3 | 47.1, 47.4 |
| prompt, 9,205 tokens | 39.1, 39.6 | 41.4, 41.9 |
| generation at 4.8k / 9.2k | 4.5-4.6 / 4.1-4.2 | unchanged (bound by the weights) |

Qwen4 (no window, its kernels' row lookup the one change) on the same 4,795 characters' 5,001 tokens: generation identical; prompt 262.8, 266.6 against 265.4, 267.7 (a first version computed a block's ring row inside the inner loops: 254 against 258-262).

### Inkling 2 Mini NVFP4

#### CPU (2026-12-09)

brisk (working tree after `271849e`) against llama.cpp `230c2d5d` (llama-bench `-ngl 0 -nopo 1`, so its prompt stays on the CPU), alternating in each round, medians of 3, 20 s pauses, `caffeinate -dims`, plugged in. brisk's prompt is `bench/prompt512.txt` (532 tokens), its generation 128 tokens from "Once"; llama-bench pp512 / tg128. The file is ggml-org's `Inkling-2-Mini-NVFP4.gguf` (17.6 GB: NVFP4 experts in layers 0-19, Q8_0 elsewhere); layers 6-17 run three times per token. (The GPU section below came later.)

| Engine | Threads | Prompt (512) | Generation (128) |
|---|---:|---:|---:|
| brisk CPU | 4 | 36.8 (35.8-38.1) | 14.5 (14.4-14.5) |
| llama.cpp CPU | 4 | 25.4 (25.0-25.4) | 12.9 (12.8-13.2) |
| brisk CPU | 10 | 60.9 (60.8-61.6) | 19.3 (19.2-19.4) |
| llama.cpp CPU | 10 | 40.8 (40.5-41.1) | 12.4 (12.2-12.6) |

Reading:

- brisk's prompt processing is 45-49% ahead, and its generation 12% ahead at 4 threads and 56% at 10 (llama.cpp gains nothing from the efficiency cores).
- **The prompt's time** is the matrix multiplies (about 85%): the NVFP4 experts through a dot-product tile that unpacks a block once for 4 tokens (a 2x2 `smmla` tile measured at half its speed, 17.9 against 35.7 tokens/s, so the i8mm set uses the dot-product kernels) and the Q8_0 projections through the existing i8mm tiles.
- **Generation** reads about 3.8 GB a token, so 14.5 tokens/s is about 55 GB/s. The loop re-reads the core's weights each pass: 1.1 GB of Q8_0 projections, 1.6 GB of NVFP4 and 0.3 GB of Q8_0 experts, 0.2 GB of float loop controllers, the 0.49 GB output.
- On repetitive text `--draft lookup` (3 guesses a round) takes generation from 19 to 28 tokens/s at 10 threads with the same output.
- Perplexity: 3.8869 on `tests/perplexity_text.txt` (llama.cpp 3.8929), 2,464 tokens in 64 s at 10 threads.

#### GPU (2026-12-09)

brisk (working tree after `1025f3c`) against llama.cpp `230c2d5d` Metal (llama-bench `-ngl 99`), alternating in each round, medians of 3, 20 s pauses, `caffeinate -dims`, plugged in. brisk's prompt is `bench/prompt512.txt` (532 tokens), its generation 128 tokens from "Once"; at depth, a 4,028-token prompt (`tests/perplexity_text.txt`, `bench/prompt512.txt` and the start of the first again) then 128 tokens, against llama-bench `-d 4096 -n 128`.

| | brisk GPU | llama.cpp Metal |
|---|---:|---:|
| Prompt, 532 / 512 tokens | 160.8 (160.0-161.0) | 146.5 (146.3-146.6) |
| Generation, 128 tokens | 18.3 (17.2-18.4) | 16.4 (16.38-16.42) |
| Prompt, 4,028 tokens | 155.8 (155.0-157.0) | |
| Generation at depth 4,028 / 4,096, 128 tokens | 17.2 (17.2-17.2) | 9.04 (9.04-9.06) |

Reading:

- brisk leads by 10% on the prompt, 12% on generation and 1.9x at depth. Its attention reads only the positions a token sees: the 1,024-position window on 40 of the 48 layer evaluations, a lane per position with the relative-position bias computed in place.
- **A generated token** is 53.6 ms of GPU time:
  - the experts about 22 ms (1.85 GB, about 82 GB/s, through an NVFP4 gemv after ggml's `kernel_mul_mv_nvfp4_f32`);
  - the loop controllers 1.9 ms (all of a layer's Q, K and V controllers in three dispatches; they were 5.8 ms as five dispatches each);
  - the attention about 1 ms;
  - the rest the Q8_0 projections and output (1.9 GB) and the serial chain of small dispatches of 48 layer evaluations (about 25 each).
- **The prompt's time** is mostly the grouped expert tiles (about two thirds); decoding E2M1 by the half-bit trick instead of a table lookup took it from 144 to 160 tokens/s.
- **Correctness:**
  - perplexity 3.8856 on `tests/perplexity_text.txt` (llama.cpp Metal 3.8735, CPU 3.8929; brisk CPU 3.8869), one token at a time 3.8834, prompt512 1.4316 (llama.cpp Metal 1.4325);
  - the logits after the eight `compare_logits.py` prompts are closer to llama.cpp Metal's (top token the same on all eight, greedy output identical for 48 tokens on six) than llama.cpp's CPU and Metal backends are to each other.

(The GPU prompt reached 184.9 tokens/s and generation 20.4 in the 2026-12-16 kernel work: see Qwen4's 2026-12-16 section and [the single-token Q8_0 gemv](#a-single-token-q8_0-gemv-after-llamacpps-qwen4-and-inkling-2-2026-12-16).)

### Gemma 4 26B-A4B Q4_0

#### CPU and GPU (2026-12-17)

ggml-org's `gemma-4-26B-A4B-it-Q4_0.gguf` (14.6 GB: 30 layers, each the dense MLP beside 8 of 128 Q4_0 experts) against llama.cpp `e31e6819`, alternating, 15 s pauses, `caffeinate -dims`, two runs each; brisk's prompt `bench/prompt512.txt` (492 tokens), generation 128 tokens from "Once"; llama-bench pp512 / tg128 (`-nopo 1` on the CPU).

| tokens/s | brisk | llama.cpp |
|---|---:|---:|
| CPU (10 threads), prompt | 154.2, 162.7 | 129.6, 128.1 |
| CPU (10 threads), generation | 31.2, 32.1 | 26.1, 27.7 |
| GPU, prompt | 357.4, 354.7 | 395.9, 391.0 |
| GPU, generation | 20.0, 20.1 | 33.9, 33.9 |

Checks:

- The prompt logits' top token matches llama.cpp's on all 8 prompts of `tests/compare_logits.py` (mean differences 0.15-0.72, as on Qwen4: 128 experts tip on rounding).
- Perplexity on prompt512: brisk CPU 4.2407, GPU 4.2530, llama.cpp 4.3090 (`tests/compare_perplexity.py`: 1.6%). Greedy text the same on brisk's CPU and GPU.
- The model is chaotic at a long prompt's last position even within llama.cpp: its CPU and Metal logits there agree to a cosine of 0.955 (brisk GPU against llama.cpp Metal 0.909).
- On the 5,081-token README text this instruction-tuned model's perplexity is about 200 (brisk CPU 200.1, GPU 184.9, llama.cpp 221.9 in 2,048-token chunks): the text, not a fault.
- A bug found on the way: for a batch of 8 tokens or fewer the experts read the half copy of their input, which the norm wrote only for a tiled batch, so they contributed nothing; that norm now always writes it.

Reading: the CPU is ahead, 22% on the prompt and 18% on generation. On the GPU the prompt is 10% behind; generation, 41% behind, takes each token's 8 experts through the grouped tile meant for batches (the one-token expert gemv takes K-quants with 256-column rows, these are Q4_0 with 704-column down rows), which is the next item.

A one-token expert path (same day): a few tokens' assignments now take the per-row gemv, from `moe_route`'s direct layout, each row picking its expert.

- `matmul_q4_0` (llama.cpp's mul_vec_q_n structure) takes an expert id per activation row: gate|up as one paired dispatch with `gelu(gate) * up`, then down.
- A first version on `matmul_k`'s generic sub-block path (Q4_0 as a further format) ran at 25.3 tokens/s. Dispatching the experts twice showed them at about 16 ms a token, near 50 GB/s for their 0.8 GB, so they moved to `matmul_q4_0`.
- Greedy text the same as the CPU's; every other Q4_0 file's prompt logits and generation bit-identical.
- GPU, alternating, two runs each: generation 33.0, 33.8 against llama.cpp's 35.6, 35.8 (was 20.0); prompt 356.1, 356.9 against 394.0, 401.9.

## Features

### Image input (M4, 2026-12-09)

Image encode time (preprocessing and the vision encoder; the language model not included), brisk `encode` against llama.cpp's libmtmd (`tests/ref/mtmd_ref`, `mtmd_encode_chunk` of the image, first encode of the process like brisk's), alternating, 20 s pauses, medians of 3, under `caffeinate -dims`; CPU 4 threads on both. The 220-token image is `tests/images/sunset.jpg` (640 x 360, encoded at 640 x 352: 880 patches); the 4,028-token one `tests/images/large.png` (2600 x 1800, scaled to 2432 x 1696: 16,112 patches).

| Projector | Image | brisk CPU | llama.cpp CPU | brisk GPU | llama.cpp Metal |
|---|---|---|---|---|---|
| Qwen3.5-0.8B mmproj Q8_0 (12 x 768) | 220 tokens | 0.444 s | 0.616 s | 0.110 s | 0.091 s |
| Qwen3.5-0.8B mmproj Q8_0 | 4,028 tokens | 78.6 s | 55.8 s | 6.03 s | 6.26 s |
| Qwen4-35B-A3B mmproj F16 (27 x 1152) | 220 tokens | 3.50 s | 5.51 s | 0.379 s | 0.416 s |

On the CPU brisk's encoder is 1.4-1.6x llama.cpp's on ordinary images (8-bit kernels for Q8_0 weights, a blocked NEON float GEMM for F16) and 0.7x on a 4,000-token image, where attention dominates (brisk computes it as two products per block of queries; llama.cpp fuses it). On the GPU the encoder (simdgroup-matrix GEMM in half tiles, a flash-attention kernel) is level with llama.cpp's Metal backend. The Pi 4 encodes Qwen3.5's 80-token `shapes.png` in 2.3 s and the 220-token `sunset.jpg` in 9.5 s.

Correctness against llama.cpp (same files; brisk's KV cache is half precision, the reference's float):

- Prompt tokens identical on every image (`<|vision_start|>` + rows + `<|vision_end|>` where the prompt says `<__media__>`). Preprocessed pixels identical on every PNG (llama.cpp's patch input holds them as F16; brisk's rounded the same way match exactly); JPEG decodes (`zune-jpeg` against stb_image) differ by at most 3-4 levels on 1-5% of the bytes.
- Qwen3.5-0.8B on the GPU, six images: embeddings cosine 0.999985-0.999997 against llama.cpp Metal (identical RGB); logits after the prompt 0.99999-0.999999, same top token, 60 greedy tokens identical on 5 of 6 images (on the sixth brisk's token 5 is the one llama.cpp's own batched pass picks; its single-token pass is 0.001 away).
- Qwen3.5-0.8B on the CPU (8-bit activations on both sides): embeddings cosine 0.994-0.9997, logits 0.995-0.9987, same top token on all six; llama.cpp's own CPU against its Metal backend: 0.991-0.999 and 0.9964. Greedy 60/60 on two images, 4-24 tokens on the others (near ties).
- Qwen4-35B-A3B, two images: embeddings 0.999999 (PNG) and 0.99984 (JPEG decode) on both backends. Its logits differ between engines by more for text alone (cosine 0.91-0.93 on a 100-token text prompt) than with an image (0.96-0.97 GPU, 0.87-0.97 CPU); llama.cpp's own CPU and Metal backends: 0.96. Descriptions correct on every image tried.
- Text-only output byte-identical to the build before image input (56243b7) for all 24 model files in `models/`, CPU and GPU, three prompts each (144 of 144).

### Image input, phase 2: Gemma 4 and Inkling 2 (M4, 2026-12-09)

Files: ggml-org's `mmproj-gemma-4-E2B-it-Q8_0.gguf` (`gemma4v`, 16 blocks x 768) with `gemma-4-E2B-it-Q4_0.gguf`, `mmproj-gemma-4-12B-it-Q8_0.gguf` (`gemma4uv`, no blocks) with `gemma-4-12B-it-Q4_0.gguf`, `mmproj-Inkling-2-Mini-Q8_0.gguf` (`inkling2v`, 23 blocks x 1024) with `Inkling-2-Mini-NVFP4.gguf`. Prompts: each file's chat template with "Describe this image." (Gemma 4) or Inkling's chat prompt with the image in its own message block; the JPEG test images as stb_image decodes them, saved as PNG, so both sides see the same RGB (with brisk's own JPEG decode the embeddings differ by a cosine of 0.9992-0.9996).

Image encode time (preprocessing and the encoder, the language model not included), brisk `encode` against llama.cpp's libmtmd (`tests/ref/mtmd_ref`), alternating, 20 s pauses, medians of 3, under `caffeinate -dims`; CPU 4 threads on both. `sunset.jpg` is 640 x 360; `large.png` 2600 x 1800 (Gemma 4 E2B: 1920 x 1296, 9,720 patches; 12B: 1296 x 864 under its 512-token cap; Inkling: 2600 x 1800 padded to 2600 x 1800, 11,700 patches); the photo 768 x 432 (Inkling: 880 patches).

| Projector | Image | Tokens | brisk CPU | llama.cpp CPU | brisk GPU | llama.cpp Metal |
|---|---|---|---|---|---|---|
| Gemma 4 E2B `gemma4v` Q8_0 (16 x 768) | sunset | 104 | 0.811 s | 1.167 s | 0.173 s | 0.164 s |
| Gemma 4 E2B | large | 1,080 | 38.0 s | 33.3 s | 3.77 s | 3.66 s |
| Gemma 4 12B `gemma4uv` Q8_0 | sunset | 104 | 0.043 s | 0.057 s | 0.019 s | 0.022 s |
| Gemma 4 12B | large | 486 | 0.165 s | 0.277 s | 0.069 s | 0.055 s |
| Inkling `inkling2v` Q8_0 (23 x 1024) | sunset | 144 | 0.929 s | 1.202 s | 0.201 s | 0.198 s |
| Inkling | photo | 220 | 1.69 s | 1.81 s | 0.307 s | 0.309 s |
| Inkling | large | 2,925 | | | 13.6 s | 13.2 s |

On ordinary images brisk's CPU encoders are 1.1-1.7x llama.cpp's; on a 9,720-patch image 0.88x (attention, as for Qwen). On the GPU they are level with llama.cpp's Metal backend (0.8-1.16x; the 12B's encoder is a few products of a few milliseconds). The Pi 4 encodes Gemma 4 E2B's 80-token `shapes.png` in 9.6 s, `sunset.jpg` (104 tokens) in 13.4 s and a 144-token photo in 20.4 s, and describes them as the Mac does (prompt 8 tokens/s, generation 2.2 tokens/s).

Correctness against llama.cpp (prompt tokens identical in every run; brisk's KV cache half precision, the reference's float):

- **Pixels**: identical to llama.cpp's on every PNG (Gemma 4 and Inkling at the F16 of llama.cpp's patch input, the 12B's F32 exactly). Gemma 4 rounds sides half away from zero where Qwen rounds half to even; Inkling pads instead of resizing.
- **Gemma 4 E2B, GPU vs Metal**, six images, 60 greedy tokens: embeddings cosine 0.9999998-0.9999999 (min row 0.999996), logits after the prompt 0.9999986-0.9999997, same top token, greedy 60/60 on all six; `large.png` (1,080 tokens, two GPU batches) 0.9999998 / 0.9999995, 30/30.
- **Gemma 4 E2B, CPU vs CPU** (8-bit activations both sides): embeddings 0.99954-0.99985 (llama.cpp's own CPU against its Metal: 0.99978), logits 0.9982-0.9996, same top token on all; greedy 60/60 on five images, 16 and 46 on two (sunset: llama.cpp's language model fed brisk's rows keeps its own token at that step, a near tie on the CPU side; tiny: llama.cpp's own CPU and Metal agree for 6 tokens).
- **Gemma 4 12B** (the image attended both ways in the sliding layers): GPU embeddings cosine 1.0000000, logits 0.9999992-0.9999998, greedy identical on all six images and on `large.png` (486 tokens, capped like llama.cpp at 512); CPU logits 0.99962-0.99970, greedy identical. Evaluating the image causally instead drops the logits' cosine to 0.94: the mask matters.
- **Inkling 2 Mini**: GPU embeddings 0.9999992-0.9999996, logits 0.99993-0.99998, greedy 40/40 on two images and 22/40 on the third, where llama.cpp's own CPU and Metal split at the same token; CPU embeddings 0.99968-0.99981 (llama.cpp's CPU vs Metal 0.99964), logits 0.99995-0.99999, greedy 40/40 on all three.
- **Descriptions**: correct on all six test images and three photos (Earth and Moon from orbit, terraced rice paddies, Death Valley badlands) on both backends for all three models.
- **Unchanged paths**: every model's text-only output byte-identical to the build before (52fbed5) for the 24 model files in `models/`, CPU and GPU, three prompts each (144 of 144), and Qwen3.5's and Qwen4's image output too (four images, two prompts, both backends: 32 of 32).
- Also checked: Gemma 4 E4B with its `gemma4v` file (GPU vs Metal: embeddings 0.9999998, logits 0.9999999, greedy 40/40 on two images), and the 12B with unsloth's `mmproj-F16` (the same encoder; 30/30 against llama.cpp on that file).

### Image input: Muse Glimmer 1.5 (M4, 2026-12-19)

Meta's `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`muse-glimmer-1.5`: a 50-layer ViT of width 1,536 with Q4_1 and Q8_0 weights, window attention, a three-layer BF16 MLP) with `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, against llama.cpp `e922afc6`'s libmtmd (`tests/ref/mtmd_ref` built against it). Prompt: `<|start|>user<|message|><__media__>Describe this image.<|eot|><|start|>assistant`, the same token ids on both sides (the image's rows between `<|image_start|>` and `<|image_end|>`).

| Image | Tokens | Embeddings, brisk GPU vs llama.cpp Metal (cosine, lowest row) | Greedy tokens agreeing | Encode, brisk GPU / llama.cpp Metal |
|---|---:|---|---:|---|
| `shapes.png` (320 x 240, one window) | 108 | 0.9999943, 0.999876 | | 0.64 s / 0.68 s |
| `sunset.jpg` decoded as llama.cpp does it, as PNG (640 x 360, two windows) | 299 | 0.9998479, 0.986205 | 32 of 32 | 1.73 s / 1.94 s |
| `large.png` (2600 x 1800, capped: 1064 x 728, four windows) | 988 | 0.9998628, 0.994510 | 32 of 32 | 6.09 s / 6.81 s |

With the encoder of 2026-12-20 (below); encode times are medians of 3, alternating, 20 s pauses, under `caffeinate -dims`. The first build (2026-12-19) measured 0.9999918 / 0.999833, 0.9999538 / 0.995792 and 0.9999131 / 0.990245, and encoded in 0.73, 2.03 and 7.23 s against llama.cpp's 1.95 and 6.92 s.

- Pixels: Pillow's Lanczos-3, as llama.cpp's `resize_pillow`, to the grid nearest the image's shape (`muse_glimmer_grid_size`, at most 1,024 merged tokens): the RGB of a PNG identical, the encoder's input within llama.cpp's half-precision rounding (0.000243).
- CPU encoder: against llama.cpp's CPU encoder, cosine 0.9987 on `shapes.png` and 0.973 (lowest row 0.525) on the sunset; llama.cpp's own CPU against its Metal backend on the sunset: 0.970 (lowest row 0.438). The model is sensitive to the 8-bit activations of the CPU's products; its greedy answer with brisk's CPU encoder is llama.cpp Metal's too (32 of 32 on the sunset).
- The language model normalises an image's rows as its token embeddings (RMS, no weight), as llama.cpp's graph does after `build_inp_embd`; without it the rows go in unnormalised.
- Answers: "a vertical traffic light with its red, yellow, and green lights all illuminated" (`serve`, an `image_url`, low effort; `generate --chat` at the default effort described it the same way), with the DFlash-2 drafter on (12.1-17.4 tokens/s).
- Tests: the CPU encoder against a plain double-precision reference (window attention by raster coordinates, 3 x 3 windows, partial at the edges), the GPU encoder against the CPU one (`metal/tests/vision.rs`); the vision GEMM now takes Q4_1 rows.

### GPU image encoder: half activations and fused products (M4, 2026-12-20)

The vision GEMM ran at about 2.6 TFLOPS (two thirds of the M4 GPU's peak) and spent much of its time reading float activations it then rounds to half. Changes, each measured on Glimmer's `large.png` (3,952 patches, GPU time, 6.91 s at the start):

| Change | GPU time |
|---|---:|
| the activations' threadgroup copy stored four halves at a time | 6.91 -> 6.86 s |
| the exact-erf GELU in the up projection's output step, the residual adds in the out and down projections' (they already accumulate) | 6.79 s |
| attention: each simdgroup's queries in registers, their threadgroup bytes reused for K and V, so 32 keys a block fit for heads of 96 (16 before) | 6.62 s |
| the MLP's intermediate written as half by the up projection and read so by the down projection | 6.37 s |
| the blocks' LayerNorm output written as half (only the q, k, v and up projections read it) | 5.98 s |

- The half outputs are exact: the products already rounded their operands to half on loading them. With 16 keys a block the new build's Glimmer embeddings are bit-identical to the old one's; with 32 they moved (a cosine of 0.9997 against llama.cpp's on `large.png`, lowest row 0.983), as any change in rounding order moves this encoder's. The softmax's running sum now adds each probability as rounded to half, as the product with V weighs it, so the weights sum to one: 0.99986 / 0.9945 on `large.png` (0.99991 / 0.990 before), 0.99985 / 0.986 on the sunset (0.99995 / 0.996), and greedy 32 of 32 on both.
- The other encoders: Gemma 4 12B unchanged (no attention); Inkling, Gemma 4 E2B, Qwen3.5 and Qwen4 within 0.99973-0.9999997 of the old build (the softmax sum); Qwen3.5 on `shapes.png` moved closer to llama.cpp (0.9999970, lowest row 0.999954, against 0.9999959 / 0.999903).
- Encode times on `large.png`, old / new build, alternating: Inkling 9.29 / 8.17 s, Gemma 4 E2B 3.66 / 3.36 s.
- Tried and dropped: the weight tile stored row-major and loaded transposed (slower), 8 x 8-blocked tiles (slower), the next tile fetched into registers during the products (slower), each thread storing two rows' weights as pairs (slower), the attention's output written as half (no change), Q4_1 bytes read as words (no change).

### Audio input: Gemma 4 (M4, 2026-12-10)

Files: the same ggml-org projectors (`gemma4a`, 12 conformer blocks x 1024, in `mmproj-gemma-4-E2B-it-Q8_0.gguf` and `...-E4B-...`; `gemma4ua`, a single 640 -> 3840 projection, in `mmproj-gemma-4-12B-it-Q8_0.gguf`) with each model's Q4_0 file. Clips made with macOS `say` and `afconvert` (sentences known in advance): 2.5-5.1 s of speech at 16 kHz s16, 44.1 kHz stereo s16, 22.05 kHz u8, 48 kHz f32 and 8 kHz s16, a 0.4 s "Hi.", 1 s of digital silence, and a 39.7 s story (two 30 s segments: 750 + 242 rows). Prompt: Gemma 4's turn with "Transcribe this audio." after the clip, 60 greedy tokens compared through the end of the turn; brisk's KV cache half precision, the reference's float.

Audio encode time (the log-mel features or frames and the encoder, decoding and the language model not included), brisk `encode` against llama.cpp's libmtmd (`tests/ref/mtmd_ref`, `mtmd_encode_chunk` of each chunk, which computes the features too), alternating, 20 s pauses, medians of 3, under `caffeinate -dims`; CPU 4 threads on both. The 2.5 s clip is `fox16k.wav`; the 39.7 s one is two segments (30 s and 9.7 s).

| Projector | Clip | Tokens | brisk CPU | llama.cpp CPU | brisk GPU | llama.cpp Metal |
|---|---|---|---|---|---|---|
| Gemma 4 E2B `gemma4a` Q8_0 (12 x 1024) | 2.5 s | 63 | 0.092 s | 0.117 s | 0.050 s | 0.050 s |
| Gemma 4 E2B | 39.7 s | 992 | 1.08 s | 2.02 s | 0.297 s | 0.419 s |
| Gemma 4 E4B `gemma4a` Q8_0 | 2.5 s | 63 | 0.095 s | 0.118 s | 0.044 s | 0.045 s |
| Gemma 4 E4B | 39.7 s | 992 | 1.08 s | 2.04 s | 0.308 s | 0.420 s |
| Gemma 4 12B `gemma4ua` Q8_0 | 2.5 s | 63 | 0.002 s | 0.001 s | 0.004 s | 0.002 s |
| Gemma 4 12B | 39.7 s | 992 | 0.017 s | 0.015 s | 0.017 s | 0.011 s |

The conformer encodes 40 s of speech in 1.1 s on four CPU cores (1.9x llama.cpp; its local attention over 12 rows is cheap, so the encoder is its products, which use the language model's 8-bit kernels) and in 0.3 s on the GPU (1.4x llama.cpp's Metal backend); short clips are level on the GPU. The 12B's encoder-free projection takes milliseconds either way. The first encode of a process reads the 0.56 GB projector in (0.3-0.4 s on the CPU when the file is not in the page cache). The Pi 4 (E2B, 4 threads) encodes 5.1 s of speech in 2.8 s and 39.7 s in 22 s, and transcribes them as the Mac does (prompt 7.6-8.2 tokens/s, generation 1.9-2.2 tokens/s).

Correctness against llama.cpp (`tests/ref/mtmd_ref`; prompt tokens identical in every run, the clip's rows between `<|audio>` and `<audio|>`):

- **Decoding**: the samples brisk's WAV decoder produces are bit-identical to llama.cpp's (miniaudio: format conversion, mono mix, linear resampler with its low-pass filter) on every file tried, 8 to 48 kHz, mono to 6 channels, 8-bit to 64-bit float, extensible headers, truncated data.
- **Features**: `gemma4a`'s log-mel spectrogram bit-identical to the one llama.cpp's CPU backend computes, on every clip; `gemma4ua`'s raw frames identical.
- **GPU vs llama.cpp Metal** (E2B 9 clips, E4B 5, 12B 4): embeddings cosine 0.999999-1.0000000 (min row >= 0.99999), logits after the prompt 0.99999-1.0000000, same top token, greedy identical through the end of the turn on all 18.
- **CPU vs llama.cpp CPU**:
  - the 12B's embeddings bit-identical (two clips) or within 4e-6 (two), logits 0.9985-0.9991 (llama.cpp's own CPU vs Metal: 0.9985-0.9992);
  - E2B and E4B embeddings 0.9988-0.99995 (llama.cpp's own CPU vs Metal 0.9997-0.99994), logits 0.9971-0.99989 (its own 0.9988-0.99993);
  - same top token and greedy identical through the end of the turn on all 18.
  - brisk's CPU conformer follows ggml's CPU arithmetic (F16 convolution columns, its vectorised exp, its dot-product orders). The two subsampling LayerNorms go through Apple's vDSP inside ggml and are not reproduced exactly, and the 8-bit activation rounding of the next products amplifies those ~1e-7 differences, which leaves one or two sensitive rows per clip at a cosine of 0.92-0.97 (llama.cpp's own CPU vs Metal shows rows down to 0.925 on the story).
- **Transcriptions** (`--chat --no-think`, "Transcribe this audio."): E2B and E4B, CPU and GPU, word for word on all seven speech clips, the 40 s story included; silence: "I'm sorry, but I cannot transcribe the audio." (E2B), "The audio is silent." (E4B). The 12B transcribes the fox, Paris, directions and story clips exactly but answers the reminder and the cats clips instead of transcribing them, and invents an essay for silence: its greedy output is llama.cpp's on the same prompt. Questions about a clip ("How tall does the speaker say the Eiffel Tower is?") and an image and a clip in one prompt are answered correctly.
- **Unchanged paths**: output byte-identical to the build before audio input (39260ab) for the 24 model files in `models/`, CPU and GPU, three prompts each (144 of 144), and every image path: Qwen3.5, Qwen4, Gemma 4 E2B, E4B and 12B (both of its projector files, which now also load their audio part) and Inkling, four images, two prompts, both backends (112 of 112).

### 8-bit K/V cache: Qwen4 and Inkling 2 on the M4's GPU (2026-12-15)

`--kv q8`: the K/V cache in ggml's q8_0 (34-byte blocks of 32 values, d = amax / 127, rounded as llama.cpp's Metal `quantize_q8_0`); decoding (up to 8 tokens) reads it directly, a prompt batch reads the layer's rows widened to halves in a scratch copy. Qwen4's QSA indexer keeps its own float keys (llama.cpp stores them as q8_0 too under `-ctk q8_0`). Default (`--kv auto` choosing halves) output byte-identical to the build before (110 of 110: 13 files x CPU/GPU x 3 prompts with the kernel variants, Qwen4 and Inkling CPU and GPU).

Accuracy: logits after the prompt (cosine / largest difference / greedy tokens agreeing of 32), the same prompt token ids on both sides, llama.cpp `230c2d5d` Metal with flash attention; the top token was the same everywhere.

| model, prompt (tokens) | brisk q8 vs llama.cpp q8_0 | brisk f16 vs llama.cpp f16 | brisk q8 vs brisk f16 | llama.cpp q8_0 vs its f16 |
|---|---|---|---|---|
| Qwen4, code (20) | 0.998237 / 0.51 / 32 | 0.994715 / 0.60 / 32 | 0.997682 / 0.42 / 32 | 0.999993 / 0.028 / 32 |
| Qwen4, prompt512 (497) | 0.973154 / 3.31 / 32 | 0.987085 / 3.52 / 32 | 0.995232 / 1.67 / 32 | 0.984544 / 2.55 / 32 |
| Qwen4, 4,872 | 0.996065 / 1.25 / 13 | 0.996400 / 1.29 / 24 | 0.998790 / 0.58 / 13 | 0.998030 / 0.83 / 32 |
| Inkling, code (24) | 0.999608 / 0.52 / 32 | | 0.999542 / 0.53 / 32 | 0.999936 / 0.22 / 32 |
| Inkling, prompt512 (532) | 0.998956 / 0.69 / 32 | 0.998304 / 0.79 / 32 | 0.996289 / 1.08 / 32 | 0.998852 / 0.80 / 32 |
| Inkling, 5,296 (the sliding layers' rings wrap) | 0.998056 / 0.90 / 22 | 0.988526 / 1.40 / 22 | 0.999610 / 0.51 / 30 | 0.992186 / 1.07 / 32 |

A build whose half-precision writers stored the q8_0-rounded values gave prompt logits bit-identical to `--kv q8` on all six. With the prediction head (`--draft`), greedy output equals plain `--kv q8` over 128 tokens on three prompts.

Memory (`brisk info --memory`, GPU; cache, then the session's total):

| | f16 | q8 |
|---|---|---|
| Qwen4, 32,768 tokens | 0.94 / 21.93 GB | 0.65 / 21.70 GB |
| Qwen4, 131,072 | 3.40 / 26.73 GB | 2.23 / 25.81 GB |
| Inkling, 32,768 | 1.25 / 17.98 GB | 0.67 / 17.52 GB |
| Inkling, 262,144 | 8.25 / 24.98 GB | 4.39 / 22.12 GB |

(Qwen4's cache does not halve: 0.32 GB of it at 32k is the indexer's float keys. The widened copy for prompt batches is scratch: one layer's keys and values for Qwen4, one slot's for Inkling.)

Speed (tokens/s, medians of 3, f16 and q8 alternating, 20 s pauses, `caffeinate -dims`): no gain. Qwen4: prompt 512 292.6 / 292.7, generation 23.2 / 23.1, prompt of 15,873 208.7 / 204.2, generation after it 18.1 / 17.5. Inkling: 161.3 / 161.3, 18.1 / 18.0, prompt of 17,024 101.9 / 101.3, generation after it 13.5 / 13.6. At 8.6k positions attention is about 6 of Inkling's 61 ms a token and limited by arithmetic rather than bytes; Qwen4's sparse attention reads few positions, and its decode attention is slower reading q8_0 (3.34 against 3.03 ms a token). The cache type is for memory: a long context that fits.

### Speculative decoding with sampling: Qwen4 and Inkling 2 on the M4's GPU (2026-12-16)

`--draft` with temperature sampling (`generate`, `agent`): each guess is taken with the probability the sampler's distribution (after temperature, top-k and top-p) gives it, otherwise a token is drawn from that distribution without the guess; with every guess taken the last row gives one more. The output is distributed exactly as plain sampling's (`Sampler::sample_guessed`; for a given seed the text differs).

Checks:

- **Unit tests** against exact sequence probabilities: a fake target, 100,000 seeds per scenario (untruncated, unsorted, top-k/top-p with guesses the cut rules out, peaked rows where every guess is taken). Chi-square under the p = 1e-6 critical value in all; dropping the guess's exclusion on rejection fails it at 21,804 against 776.
- **Qwen3-0.6B**, 400 plain runs against 400 drafted with disjoint seeds, a two-sample chi-square per position: smallest p 0.046 of 24 informative positions at T 1.5, 0.19 at T 1 top-k 20.
- **Greedy and plain sampling unchanged:** 92 of 92 token streams identical to the previous build (4 small files x CPU/GPU x 2 prompts x greedy, two sampled configurations and greedy lookup at 5 and 2 guesses; a draft model; Qwen4 with its head at 1 and 2 guesses and sampled; Inkling greedy lookup and sampled).

`generate --gpu -n 200`, tokens/s, medians of 3 seeds, configurations alternating (Qwen4 T 1.0 top-p 0.95 top-k 20; Inkling T 1.0 untruncated); guesses accepted in brackets:

| model, prompt | no draft | lookup (5 guesses) | MTP head, 1 guess | MTP head, 2 |
|---|---|---|---|---|
| Qwen4, palindrome | 23.0 | 18.5 (17%) | 30.3 (93%) | 28.4 (73%) |
| Qwen4, repeat the code | 22.5 | 29.1 (59%) | 30.5 (95%) | 30.4 (80%) |
| Inkling, palindrome | 14.4 | 11.1 (15%) | | |
| Inkling, repeat the code | 14.2 | 11.8 (14%) | | |

Inkling, repeat prompt, `-n 600`: no draft 12.8, lookup 10.9 (34%), lookup with 2 guesses 14.5 (51%). Sampled guesses survive less often than greedy ones, so a round's expected gain is smaller and lookup's 5 guesses lose to no draft on fresh text.

`brisk agent`, the 5 bench tasks once each at the published sampling (T 1.0):

| | passed | wall s | generated | tokens/s | guesses accepted |
|---|---|---|---|---|---|
| Inkling | 5/5 | 1398 | 16,019 | 13.4 | |
| Inkling, lookup | 5/5 | 1632 | 17,512 | 11.9 | 3,718 of 11,200 |
| Qwen4 | 5/5 | 387 | 4,959 | 20.2 | |
| Qwen4, lookup | 4/5 | 436 | 4,730 | 18.7 | 1,375 of 3,916 |
| Qwen4, MTP head | 5/5 | 518 | 7,397 | 22.6 | 3,471 of 3,933 |

(Wall time follows the tokens and steps, which vary with the seed; the failure is the model's, not the engine's.)

Inkling's own drafter (DSpark: 3 layers reading the target's hidden states, block 8) is not in brisk. Measured in unsloth's llama.cpp (branch `inkling2-dspark-0a9105de4`, Metal, flash attention), the same rendered prompt, 400 tokens at T 1.0 untruncated, 3 seeds:

| | tokens/s |
|---|---:|
| no drafter | 16.9 |
| DSpark (Q8_0, 0.50 GB), 2 guesses (49-60% accepted) | 16.3 |
| DSpark, 3 guesses | 15.2 |
| the older padded-vocabulary file, 2 / 3 guesses | 13.9 / 13.3 |

On the M4's GPU a verification batch costs nearly as much as a token and half the guesses fail under sampling, so it gains nothing; not ported.

(brisk on the same runs: 14.2, the generate sampler sorting the 200,000 logits for top-k 0; 16.4 greedy. `generate` and `serve` now draw untruncated sampling from the softmax in id order, as the agent does: 17.8, 17.8, 17.7 on seeds 1-3; the same distribution, other text for a seed; greedy and truncated sampling unchanged.)

### `brisk serve --draft`: Qwen4's prediction head on the M4's GPU (2026-12-16)

The same requests to `serve --gpu` with and without `--draft models/mtp-Qwen4-35B-A3B-Q8_0.gguf`, temperature 0: a three-turn conversation reusing its prefix, a streamed answer, max_tokens 3, a stop string, another conversation and back (which rolls the session and the drafter back).

- All 8 answers identical.
- Generation, tokens/s, plain / drafted (guesses accepted): 24.4 / 29.7 (103 of 116), 24.4 / 30.2, 24.6 / 27.8, 25.2 / 30.3, 25.4 / 29.5, 25.1 / 30.9, 24.9 / 29.6 (140 of 159); sampled at temperature 1.0, 24.8 / 28.7.
- Qwen3-1.7B with `lookup` and with Qwen3-0.6B as draft model, GPU and CPU: the 8 greedy answers identical to the plain server's; a 96-token context filled to its end with each drafter (greedy and sampled) without error.
- `generate` and `agent` (four modes on Qwen3-1.7B: the logged messages) unchanged against the build before.

The head as the default (no `--draft`), the same requests against `--draft none`: all 8 answers identical; 24.6 / 30.1, 24.9 / 30.4, 24.7 / 27.9, 25.3 / 30.0, 24.7 / 28.6, 24.2 / 30.2, 24.2 / 29.0, sampled 24.0 / 28.4. `generate --temp 0 -n 200`: 24.9 / 31.2, the same tokens. At `--ctx 131072` (26.7 GB with 22.5 GB free) the head, 2.0 GB, would have made the session too big to fit, and was left out with a note.

With images (2026-12-16; the head and `lookup` now draft with `--mmproj`), greedy, plain / drafted: Qwen4 `generate` with the default head, a traffic-light picture (90-token prompt) 23.8 and 24.6 / 27.6 and 28.8 (88 of 111 guesses accepted), two pictures (308 tokens) 24.9 / 27.8 (138 of 162), the same text each time; `serve --mmproj` with the head against `--draft none`, two turns on a picture, a text request and the picture again: all 4 answers identical, 20.8-21.3 / 26.5-28.9 (136 of 145). `lookup` on Gemma 4 E4B and Inkling 2 Mini with a picture: the same text as without it (on Inkling's answer it loses, 17.2 / 12.8, as lookup does on most prose).

### `brisk serve`: prefix reuse with Qwen3.5, Qwen4 and Inkling (2026-12-16)

Before checkpoints, every request to these models re-evaluated its whole prompt: their recurrent states (Qwen3.5, Qwen4) and convolution histories (Inkling) step back only a few positions, and a request's prompt diverges from the session further back than that (after the previous answer). Now the server keeps the state 8 tokens before each prompt's end. The server's test conversation on the GPU (three turns, the first prompt again three times, another conversation, back), tokens reused / prompt, before and after:

| request | Qwen3.5 0.8B before | after | Qwen4 before | after | Inkling before | after |
|---|---|---|---|---|---|---|
| turn 2 | 0 / 209 | 19 / 209 | 0 / 162 | 29 / 162 | 0 / 50 | 23 / 50 |
| turn 3 | 0 / 386 | 201 / 386 | 0 / 181 | 154 / 181 | 0 / 64 | 42 / 64 |
| the first prompt again (x3) | 0 / 27 | 19 / 27 | 0 / 37 | 29 / 37 | 0-30 / 31 | 23-30 / 31 |
| a picture's second turn (Qwen4 `--mmproj`) | | | 0 / 116 | 85 / 116 | | |

(Turn 2 reuses only the first prompt: the client sends the answer back without its reasoning, so the conversation diverges right after it. The other conversation and the way back reuse nothing, as the session holds one sequence.) A checkpoint at the prompt's last token instead reused 7 more tokens on Qwen4 and Inkling (a repeated Qwen4 prompt in 0.05 s rather than 0.17 s) but none of Qwen3.5's turns: its generation prompt ends with an empty `<think></think>` block that the answered turn no longer has. Qwen3.5 on the CPU reuses the same (19, 200, 19).

- **Answers at temperature 0:** the same as before except where a reused prompt's last tokens, evaluated as their own batch, round differently from the whole prompt's batch, as reuse does on any model: Qwen4's GPU logits differ by up to 0.009 and two answers took another word; Inkling one answer, late in its reasoning; Qwen3.5's CPU two. The same with Qwen4's prediction head, whose guesses kept being accepted.
- **Resuming from a checkpoint** against rolling back in place after the same prompt: the logits bit-identical on both backends for Qwen3.5 0.8B, Qwen4 and Inkling (497- and 532-token prompts, 20 to 900 tokens generated in between). Inkling falls back to restarting once its sliding rings no longer hold the checkpoint's window (the CPU after 900 tokens, the GPU's larger rings after 1,100).
- **Generation speed** is unchanged (old and new binaries alternating on Inkling: 12.5-15.0 and 11.5-15.4 tokens/s, the machine slower that hour than earlier).
- **Memory:** the estimate now counts the snapshots and checkpoints the sessions hold: Qwen4 at 8,192 tokens on the GPU 20.73 to 21.40 GB.

A fix (2026-12-19): whether Inkling's sliding rings still hold a checkpoint's window was judged from the session's current position, not the highest position written. After a rollback that left the session below its earlier end, a later rollback could take a checkpoint whose window the rings had already overwritten.

- **Reproduced** with `serve -v` on the GPU (window 1,024, rings of 1,536):
  1. a 896-token prompt;
  2. a 1,205-token one sharing it, with 420 tokens generated (1,625 written);
  3. that prompt again (back to its checkpoint at 1,197, 12 tokens);
  4. the first prompt with another question: it reused 888 tokens, attending to rows 0-88 that positions 1,536-1,624 had overwritten.
- Its logits against a fresh server's: cosine 0.982, largest difference 3.51 (the top token the same); normal reuse differs only by rounding.
- **The fix:** both sessions (CPU and GPU) now track the highest position written since the last restart.
- **After it:** the same sequence restarts at the last request (0 reused), and its logits are bit-identical to a fresh server's, on the GPU and on the CPU (rings of 1,280; 200 tokens generated in the second request); the third request still reuses 1,197.

### A single-token Q8_0 gemv after llama.cpp's: Qwen4 and Inkling 2 (2026-12-16)

Run twice in the decode pass:

| Inkling, a token | ms | GB | GB/s |
|---|---:|---:|---:|
| the Q8_0 projections (q, gate, rel, sink, k, v) | 13.3 | 1.01 | 76 |
| the output projection | 4.3 | 0.36 | 84 |
| the experts | 20.1 | 1.72 | 86 |

- llama.cpp's `kernel_mul_mv_q8_0_f32` on the 201024 x 2304 output matrix (too large to stay cached): 4.67 ms, 105 GB/s, against brisk's 5.5.
- `matmul_q8` takes its shape: a threadgroup per row pair, its 4 simdgroups each with 8 blocks in flight, 4 lanes per block (matmul_k: a simdgroup per row pair, a lane per block). It serves one token's gemv when every matrix of the dispatch is Q8_0 (up to three, with the epilogues).
- Greedy tokens the same on all 58 runs of the 15 files (CPU and GPU, two prompts); the 10 GPU runs of files with Q8_0 matrices (Qwen4, Inkling, Gemma 4) differ only in rounding (prompt logits' cosine 1.0000000, the same top token).

Generation, `--gpu --temp 0 -n 200`, before / after, two runs each alternating:

| Model | Before | After |
|---|---|---|
| Inkling | 18.3, 18.2 | 20.1, 20.0 |
| Qwen4 | 22.9, 22.8 | 24.7, 25.4 |
| Gemma 4 E4B | 29.8, 29.7 | 30.3, 30.2 |
| Gemma 4 12B | 13.3, 13.3 | 13.5, 13.5 |
| Qwen4 with its prediction head (unchanged: the verification batch is matmul_k's) | 32.2, 31.6 | 31.9, 32.6 |

- Tried and dropped: matmul_k's split mode for every Q8_0 matrix (17.6 against 18.2); a concurrent encoder letting the layer's independent projections overlap (+1.5% before the new kernel, nothing after).
- **The NVFP4 expert gemv** is llama.cpp's kernel (its `test-backend-ops` on the same shapes: 101 GB/s for gate/up, 79 for down, whose 18 blocks a row leave lanes idle). Then `ink_gemv_nvfp4` took R rows a simdgroup (8 for down, 4 for gate/up) with the lane pairs taking (row, block) units in turn, so none idles:
  - Inkling 20.0, 20.0, 20.1 / 20.4, 20.4, 20.5 (greedy), with lookup drafting 15.9, 15.8 / 16.3, 16.3;
  - greedy tokens unchanged on 4 prompts with and without lookup and on the CPU;
  - 4 simdgroups a threadgroup instead of 2 no faster.
- What is left in the "norm" profile section is mostly the profile's own per-section command buffers (20 extra dependent dispatches a layer, 960 a token, cost 1 ms): skipping the loop controllers (F32 weights, about 340 MB a token) saves 2.9 ms, the depth mixes 1.6 ms.

### The batched attention's scores buffer (2026-12-19)

Each threadgroup scored its 16 query rows over the whole context, so the buffer was 256 threadgroups x 16 x context x 6 bytes, 805 MB at 32,768 tokens. A threadgroup now scores at most 4,096 positions (`SCORE_CHUNK`): a longer span is split, each split writing its partial sums (the kernel's existing partial output) and `attention_combine` merging them; a sliding layer's block spans its window and tokens and is never split.

GPU scratch at 32,768 tokens: Glimmer 0.31 GB against 0.96 (the session 15.41 GB against 16.06), Qwen4 0.41 against 1.07.

| Perplexity on README.md, GPU | Before | After |
|---|---:|---:|
| Gemma 3 1B | 27.8473 | 27.8475 |
| Qwen3-1.7B | 17.8953 | 17.8957 |
| Qwen4 | 4.6486 | 4.6417 |
| Glimmer | 4.8890 | 4.8888 |

Qwen4's greedy generation after README with `--kv q8` identical; Glimmer's prompt of 4,795 tokens 45.9, 44.4 before against 45.0, 45.6 after.

### Drafted rounds of dense models on the 8-token tile (M4, 2026-12-20)

A drafted round's verification (2 to 8 tokens) of a dense model ran on the multi-token gemv, which reads every weight once per token; only Glimmer and its drafter took the 8-token tile. Now every dense model takes the tiles for such batches unless it holds ternary matrices: those have no 8-token tile, and their gemv beats the grouped tile. Q4_0 matrices have their own 8-token tile in the same design as Q4_K's (`matmul_mm8_q4_0`: a lane's 32 weights per step are one whole block).

`generate --gpu --chat --draft lookup`, 200 tokens of a prompt asking to repeat 45 lines of Rust with a function renamed, the previous build and this one in turn. Tokens/s; the text identical on every file. The Gemma 4 and Qwen3.5 Q4_K_M files were requantised from their Q4_0 files with `llama-quantize --allow-requantize`, to exercise those architectures' tiled paths.

| File | Before | After |
|---|---:|---:|
| Mistral-7B-Instruct-v0.3 Q4_K_M | 13.7 | 35.5 |
| Llama-3.2-3B-Instruct Q4_K_M | 38.8 | 87.8 |
| Phi-4-mini Q4_K_M | 38.6 | 73.4 |
| SmolLM3-3B Q4_K_M | 32.2 | 40.2 |
| Qwen3-1.7B Q4_K_M | 52.8 | 59.3 |
| SmolLM2-1.7B Q4_K_M | 66.2 | 112.3 |
| Qwen2.5-1.5B Q4_K_M | 90.0 | 204.1 |
| DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M | 37.3 | 64.2 |
| LFM2-1.2B Q4_K_M | 137.4 | 310.6 |
| Llama-3.2-1B Q4_K_M | 103.1 | 188.3 |
| Gemma-3-1B Q4_K_M | 72.2 | 101.0 |
| Gemma-4-E2B Q4_K_M (requantised) | 64.8 | 147.8 |
| Qwen3.5-0.8B Q4_K_M (requantised) | 172.0 | 299.8 |
| Gemma-4-12B Q4_0 | 18.2 | 38.3 |
| Gemma-4-E4B Q4_0 | 50.1 | 99.2 |
| Gemma-4-E2B Q4_0 | 92.2 | 167.3 |
| Qwen3-1.7B Q4_0 | 53.0 | 60.5 |
| Qwen3-1.7B pure Q4_0 | 63.8 | 67.9 |
| LFM2-1.2B Q4_0 | 198.5 | 363.5 |
| Gemma-3-1B pure Q4_0 | 126.8 | 212.0 |
| Qwen3.5-0.8B Q4_0 | 195.2 | 260.7 |
| Qwen3-0.6B Q4_0 | 109.1 | 113.4 |
| Qwen3-0.6B pure Q4_0 | 113.7 | 121.5 |

- The gains are largest where many guesses are taken (Qwen3's and SmolLM3's reasoning took few here). Before, drafting could cost more than it saved: Llama-3.2-3B drafted at 38.8 against its plain GPU generation of about 46 (the Phase 7 table).
- One-token decoding and long prompts are unchanged; a prompt's last few tokens, when they form a batch of 2 to 8, now take the tiles too.

### Drafted rounds' attention on the batched kernel (M4, 2026-12-21)

At agent depths Muse Glimmer with its drafter generated well below its short-context speed (4.5-7.1 tokens/s in the 12-19 agent runs). At 14,721 tokens of context (brisk's own source and a coding question) a drafted round took about 475 ms of GPU time, 268 ms of it in `attention_small`, against about 240 ms a round in all at a short context. That kernel takes one threadgroup per (token, key/value head, block of 8 query heads, 128 positions), so in an 8-token round with Glimmer's 16 query heads per key/value head every key and value row is read 16 times. The batched kernel (the prompt's) reads each row once for all of the round's tokens and heads.

Batches of 2 to 8 tokens now take the batched kernel when the heads are at most 128 wide, except with sparse attention (Qwen4: the small kernel walks each token's kept blocks) and `--kv q8` (the batched kernel would widen the layer's whole cache every round); `BRISK_ATTN_SMALL` keeps the small kernel, to compare. Gemma 3 and 4 (heads of 256 and 512) were slower with it, 3-9%, so they keep the small kernel.

Alternating with `BRISK_ATTN_SMALL`, 2 runs each, the text byte-identical in every pair (raw: `bench/results/MacBook-Air-attention-2026-12-21.md`). Lookup drafting, 200 tokens of the Rust repeat prompt; Glimmer with DFlash-2:

| | small kernel | batched |
|---|---:|---:|
| SmolLM2-1.7B Q4_K_M | 106.8-106.9 | 198.6-204.0 |
| Llama-3.2-1B Q4_K_M | 174.1-188.3 | 221.0-226.4 |
| LFM2-1.2B Q4_K_M | 286.2-299.0 | 344.4 |
| Phi-4-mini Q4_K_M | 73.1 | 81.4-81.6 |
| Qwen3-1.7B Q4_K_M | 56.2-57.9 | 59.2-59.3 |
| Muse Glimmer, the 300-token code answer | 15.9-16.0 | 16.9 |
| Muse Glimmer, 4,046 tokens of context, 200 tokens | 9.9-10.8 | 13.5-14.0 |
| Muse Glimmer, 14,721 tokens of context (one run each) | 8.6 | 11.2 |

Earlier runs of the same comparison: Mistral 7B 14.2 to 18.4 (4,046 tokens of context), Llama 3.2 3B 82.7-84.5 to 95.9-96.5 and Qwen2.5 1.5B 186-191 to 196-207 (the repeat prompt).

#### A kernel for the round (`attention_round`)

The batched kernel takes one token's queries a threadgroup (16 rows: Glimmer's 16 heads a key/value head), so it still reads each key and value row once a token, and it splits the context only every 4,096 positions (about 64 threadgroups at 14,721 tokens) with the scores in device memory. `attention_round` takes all of a round's queries of a key/value head (tokens times heads, up to 128 rows, a simdgroup per 8) in one threadgroup per (key/value head, split), so a row is read once a round:

- per 32 positions the keys and values are staged in threadgroup memory;
- the scores and the weighted values are 8 x 8 products on the matrix unit, the softmax online in registers (a row's elements of a fragment are on the 4 lanes that differ in bits 0 and 3, two shuffles combine them);
- splits of at least 128 positions, enough for about 64 threadgroups, merged by `attention_combine`.

It serves heads of 64 and 128 (other heads of at most 128, as Phi-4-mini's 96, keep the batched kernel); `BRISK_ATTN_NO_ROUND` keeps the batched kernel. `metal/tests/attention.rs` checks it against a float reference: causal, a sliding window over a ring, a DFlash block, several splits.

At 14,721 tokens of context Glimmer's round attention now takes 22.9 ms a round (`BRISK_GPU_PROFILE`), against 268 ms with the small kernel, and the whole round about 228 ms, close to the 240 ms of a short context. Against the batched kernel, the text byte-identical in every pair:

| | batched | `attention_round` |
|---|---:|---:|
| Muse Glimmer + DFlash-2, the 300-token code answer (2 runs each) | 17.3 | 17.5 |
| Muse Glimmer + DFlash-2, 4,046 tokens of context | 13.8 | 15.2 |
| Muse Glimmer + DFlash-2, 14,721 tokens of context | 13.9 | 14.7 |
| Mistral 7B, lookup, 4,046 tokens of context | 17.6 | 19.3 |
| Qwen2.5-1.5B, lookup, the repeat prompt | 213.3 | 239.5 |
| SmolLM2-1.7B | 204.2 | 214.9 |
| LFM2-1.2B | 354.8 | 366.6 |
| Llama-3.2-1B | 224.2 | 236.9 |
| Llama-3.2-3B | 99.8 | 104.8 |
| Qwen3-1.7B | 60.3 | 60.7 |

With the small kernel Glimmer had generated 8.6 tokens/s at 14,721 tokens of context (11.2 batched in that run): 1.7x in all.

#### Prompts on `attention_round` too

A prompt's attention took the batched kernel, whose threadgroup holds 16 query rows: for Glimmer (16 heads a key/value head) one token, so a key or value row was read once a prompt token. `attention_round` now takes prompts as well, in blocks of 128 query rows (8 tokens for Glimmer, 32 for 4 heads a key/value head), one split writing the result directly; the same heads (64 or 128) and exceptions.

- Glimmer, 14,721-token prompt, `BRISK_GPU_PROFILE`: attention 50.1 s of GPU time with the batched kernel, 24.8 s with `attention_round` (12.9% of the prefill to 6.4%). The matrix products are 93% of it, at about 70% of the GPU's peak; the Air's clock falls over a six-minute prefill, so its wall-clock rate moved between 28 and 48 tokens/s from run to run, for either kernel.
- Glimmer, 4,046-token prompt: 52.4 and 51.7 tokens/s batched, 54.0 and 53.4 with `attention_round`.
- Other models, tokens/s of the prompt, batched then `attention_round`, 2 runs each, text identical:

| | ~500 tokens | 4,046 tokens |
|---|---|---|
| Llama-3.2-1B Q4_K_M | 1110-1137 / 1169-1205 | 845-875 / 1108-1148 |
| SmolLM2-1.7B Q4_K_M | 664-676 / 704-712 | 490-492 / 673 |
| Qwen3-1.7B Q4_K_M | 790-794 / 806-819 | 603-617 / 736-739 |
| Llama-3.2-3B Q4_K_M | 435-437 / 444-445 | 342-344 / 400-402 |
| LFM2-1.2B Q4_K_M | 1124-1129 / 1121-1129 | 1045-1046 / 1188 |
| Mistral-7B Q4_K_M | 170-171 / 173 | 120-146 / 132-150 |

## Coding agent

### Qwen4 against Inkling on the easy tasks (2026-12-11)

`brisk agent` on the five tasks in `bench/agent/tasks`, run by `python3 bench/agent/run.py --models qwen4,inkling --repeat 2` (and `--models qwen4-draft`): each task's fixture copied to a fresh directory, the agent run with `--yes --gpu --max-steps 40`, the task's hidden tests copied in afterwards and its check run. MacBook Air M4, plugged in, 20 s between runs, brisk built from this tree. Sampling: the publishers' settings (Qwen4 temperature 1.0, top-p 0.95, top-k 20; Inkling temperature 1.0 untruncated), seeds 1 and 2; the reasoning effort the templates' default (high). `qwen4-draft` is Qwen4 with its prediction head (`--draft mtp-Qwen4-35B-A3B-Q8_0.gguf`), greedy, one run.

The tasks: `fix-wordfreq` (two bugs in a word-frequency module, one only stated in a docstring), `add-feature` (a method and its test), `roman-spec` (two functions to a docstring specification, with the invalid inputs to refuse), `refactor-report` (extract a helper from three copies, output unchanged), `rust-ring` (two bugs in a Rust ring buffer).

| model | passed | steps (mean) | generated tokens (mean) | context at the end (mean) | tool calls (failed) | wall s (median / mean) | generation tokens/s |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B Q4_K_M | 10/10 | 5.6 | 1,178 | 3,633 | 62 (1) | 59 / 83 | 21.1 |
| Inkling 2 Mini NVFP4 | 10/10 | 7.6 | 3,874 | 7,079 | 75 (8) | 146 / 321 | 13.6 |
| Qwen4 + prediction head, greedy | 5/5 | 5.0 | 872 | 3,148 | 28 (0) | 50 / 66 | 25.0 (94% of guesses accepted) |

Per task (steps, generated tokens, seconds; seeds 1 and 2):

| task | Qwen4 | Inkling |
|---|---|---|
| add-feature | 5, 740, 63 / 4, 560, 46 | 7, 873, 84 / 9, 1,523, 146 |
| fix-wordfreq | 4, 622, 46 / 4, 498, 49 | 7, 1,543, 129 / 5, 1,100, 101 |
| refactor-report | 4, 532, 51 / 4, 491, 49 | 6, 764, 81 / 4, 665, 71 |
| roman-spec | 9, 2,500, 137 / 12, 4,457, 257 | 10, 10,852, 845 / 10, 17,384, 1,389 |
| rust-ring | 4, 560, 59 / 6, 815, 74 | 11, 2,117, 202 / 7, 1,914, 166 |

What it shows, with ten runs a model on five small tasks:

- Both models solve all of them, so the tasks do not separate them on success; they separate them on cost. Qwen4 reaches the same result in fewer steps, with a third of the generated tokens and a quarter of the time (Inkling's median run 2.5x Qwen4's, its mean 3.9x).
- Most of the gap is reasoning:
  - Inkling at its default effort reasons at length: on `roman-spec` 10,000-17,000 tokens, which also takes its context to 14-21k and its generation down to about 13 tokens/s from 17 at short depths;
  - it makes more failed calls (8 against 1: edit_file text that did not match, a command that failed) that it then recovers from.
- Qwen4 generates faster on this Mac in any case (21 against 17 tokens/s at short depths).
- Differences between the two seeds of one model are as large as some differences between the models, and the tasks are modest; harder tasks (several files, a failing build, ambiguity) are needed before reading the pass rates as a ranking.
- The prediction head speeds Qwen4's generation by 18% here (greedy, so its outputs are not the sampled runs').

The cache across steps: what a step evaluates after the first (the tool results and the next header), from the transcripts of the 20 runs above:

| | steps | tokens evaluated per step (median / mean / max) | seconds (median / mean) | a full re-evaluation of the context instead (median / mean, at the first prompt's rate) |
|---|---|---|---|---|
| Qwen4 | 46 | 156 / 256 / 1,142 | 1.08 / 1.43 | 10.6 s / 13.0 s |
| Inkling | 66 | 242 / 264 / 984 | 2.55 / 2.87 | 23.7 s / 37.8 s |

No step re-evaluated anything: the model's own tokens stay in the cache.

- In 109 of the 112 steps they were exactly the template's rendering of the parsed turn, so the session held the full render token for token. In the other 3 (all after turns of hundreds to thousands of tokens) the tokens from some point of the turn differ from what re-tokenizing the rendered text gives, and were kept as the model wrote them.
- At a new user message the cost is the same: the message and the header.
- **Interactive sessions** (a pty, the add-feature fixture, a second request after the first answer, `--yes`):
  - Qwen4 evaluated 55 tokens for the second message with 3,078 kept (11 steps, 4,214 tokens in context, both requests done, tests passing, 122 s);
  - Inkling 48 tokens with 5,249 kept (12 steps, 7,928 in context, both done, 339 s; its last steps ran at 5-14 tokens/s and its prefills at 28-80 tokens/s, with 3.9 GB of swap in use on the machine, so that session's speed is not representative).
- Qwen3-1.7B, whose template drops the reasoning of turns before the last user message, re-evaluated 489 tokens from its first answer on at the second message (0.76 s), where appending would have taken about 30.

The prediction-head runs first failed 3 of 5 with "the prediction head lost step with the target": when the model's end token came as an accepted guess, the agent rolled the session back within the last batch, and the head, which learns of rollbacks only through `observe`, met the next prefill batch out of step. With `observe` after the agent's rollbacks, the rerun above passed 5 of 5.

### The harder tasks (2026-12-16)

Five harder tasks added to `bench/agent/tasks`, each checked to fail its hidden tests as shipped and pass with a reference solution:

- `cache-bugs`: an LRU and a TTL cache with bugs given only as symptoms; the visible tests pass.
- `calc-spec`: an expression evaluator to a detailed specification: precedence, right-associative `^`, unary signs, int or float results, errors with positions.
- `rust-intervals`: a Rust interval set that merges and splits, checked against a model over random operations.
- `crash-trace`: a report CLI's crash whose fix uncovers two more bugs across three modules, with time zones.
- `close-pairs`: make an O(n²) count fast for 100,000 points without changing any result.

Run by `python3 bench/agent/run.py --models qwen4-draft,inkling --tasks cache-bugs,calc-spec,rust-intervals,crash-trace,close-pairs`, seed 1, sampled with the publishers' settings, 1800 s a run; `qwen4-draft` is Qwen4 with its prediction head (now the default). The runs are in `bench/agent/results/2026-12-16-m4-gpu-hard.*`.

| task | Qwen4 + head (steps, generated, seconds) | Inkling |
|---|---|---|
| cache-bugs | pass: 10, 3,533, 189 | pass: 12, 6,032, 429 |
| calc-spec | pass: 19, 13,066, 665 | fail: turn limit (3, 16,488, 1,030) |
| rust-intervals | pass: 32, 20,555, 1,173 | pass, context full: 14, 25,561, 1,711 |
| crash-trace | pass: 12, 3,357, 183 | pass: 10, 5,988, 407 |
| close-pairs | fail: turn limit (3, 16,478, 892); rerun: pass (timed out at 1,800 s, still checking its own work) | fail: turn limit (3, 16,481, 1,041); rerun: fail, turn limit |
| passed | 4/5 (5/5 with the rerun) | 3/5 |
| generation tokens/s | 20.9 (80% of guesses accepted) | 16.1 |

Every failure is the same: the model reasons through one whole turn (16,384 tokens) without writing a file or calling a tool, and the run ends there.

- Inkling did so on `calc-spec` hand-tracing parses it had already got right, and on `close-pairs` twice, the second time proving that float cell boundaries cannot lose a pair.
- The first `close-pairs` text asked for 100,000 points in two seconds "for every input", which reads as a worst case (all points equal) that cannot be met, and both models spent their turn on it. The text now says what is timed (uniform points in a 1000 × 1000 square, d = 1) and that dense inputs may stay slow but must give the same results; the hidden tests did not change.
- Unlike the five easy tasks, these separate the models on success, not only on cost; with one seed each, that is an indication, not a ranking.

A reasoning budget (2026-12-17): a turn still reasoning after 12,288 of its 16,384 tokens has its reasoning closed for it, a short note and the block's end tag in the model's own turn (Qwen's "thinking budget"), and goes on with 4,096 tokens to act; the turn limit ended the run before. The two failing tasks again, seed 1 (`bench/agent/results/2026-12-17-m4-gpu-budget.*`):

- **Qwen4 + head** passed both without reaching the budget (`calc-spec` 11 steps, 526 s; `close-pairs` 11 steps, 721 s).
- **Inkling passed `close-pairs`:** its third turn reasoned to the budget, took the note and wrote its solution in the same turn (15,766 tokens, 1,254 s), then tested it in 8 more steps (1,767 s in all, 100,000 points in 0.22 s).
- **Inkling on `calc-spec`:** the budget fired too and Inkling acted (a script checking Python's number semantics, not the evaluator), then reasoned at length again and the run reached its 30-minute limit. At about 13-16 tokens/s a budget-length turn is a quarter of an hour, so Inkling's lower reasoning efforts are what is left to try.

#### Gemma 4 26B-A4B (2026-12-17)

Gemma 4 26B-A4B as a coding agent (2026-12-17; `gemma-26b` and `gemma-26b-think` presets, seed 1, `bench/agent/results/2026-12-17-m4-gpu-gemma.*`).

- **Thinking off** (its template's default): it passed `fix-wordfreq` in 60 s but declared `cache-bugs` done with the bug left, and on `calc-spec` repeated a `write_file` without its `path` ten times; that run was stopped.
- **Thinking on** (`--effort on`):
  - `cache-bugs` pass (975 s), `rust-intervals` pass (607 s, the fastest of the three models), `close-pairs` pass (723 s of the agent's time);
  - `calc-spec` failed with a full context after `edit_file` and `write_file` calls without their path (arguments render sorted by name in Gemma's format, so the path came after a 4,000-character text) and with read_file's line numbers pasted into the new text;
  - `crash-trace` ended after one step: a call with an unclosed string (`path:<|"|>.}`) did not parse, and the agent took the turn for its answer.
- **Two agent faults and a format trap, so the agent changed:**
  - a turn whose calls all fail to parse gets a note asking for the call again (at most 3 turns in a row) instead of ending the run;
  - the file tools' path argument is `file_path` (sorting before `new_text`, `old_text` and `text`; `file` measured worse, as Qwen4 wrote `file_path` for it, 2 failed calls a task; `path`, `file` and `content` are still taken);
  - new text or a file's text that carries read_file's line numbers on every line is refused.
- **After the change:** Qwen4 on the easy tasks had no failed call (`fix-wordfreq` 41 s, `add-feature` 51 s). Gemma again: `calc-spec` pass (12 steps, 1,147 s), `crash-trace` fail (20 steps: it fixed the time zones and the stray logout but not the events out of order).
- So 4 of 5 for Gemma (thinking on, after the fixes), as Inkling, against Qwen4's 5. It generates fastest (27-33 tokens/s) but reasons at Inkling's length (17,000-42,000 characters a turn on `calc-spec`).

#### Muse Glimmer 1.5 (2026-12-19)

Muse Glimmer 1.5 as a coding agent (2026-12-19; `glimmer-high` preset: `--effort high`, the publisher's sampling, its DFlash-2 drafter; seed 1, 5,400 s a run; `bench/agent/results/2026-12-19-m4-gpu-glimmer.*`): 5 of 5 at the first attempt, with no failed tool call.

| Task | Steps | Seconds |
|---|---:|---:|
| `cache-bugs` | 15 | 1,755 |
| `calc-spec` | 10 | 2,376 |
| `rust-intervals` | 17 | 1,760 |
| `crash-trace` | 18 | 882 |
| `close-pairs` (it read the task as stated; Qwen4 and Inkling first needed its text clarified, then a reasoning budget) | 14 | 4,718 |

- It reasons less than Inkling and Gemma (5,000-21,000 tokens a task) but generates at 4.5-7.1 tokens/s with the drafter (7.1 on `crash-trace` and `rust-intervals`, 11-19k of context; 4.5 on `close-pairs`, 24k), so a task takes 1.5x (`rust-intervals`) to 9x (`cache-bugs`, without the drafter) Qwen4's time.
- The drafter's guesses were 39% accepted (36,191 of 92,981), as in the plain benchmark. On `cache-bugs` the memory check left it out (19.87 GB needed, 18.90 GB free at the start) and that run generated at 4.2 tokens/s.

## Small models on the M4 (October 2026)

MacBook Air M4 (4 performance + 6 efficiency cores, 32 GB). The phases' measurements of the small models, oldest first; [Where brisk stands](#small-models-on-the-m4-2026-10-26) has the final sweep.

### llama.cpp baseline (2026-10-05)

llama.cpp commit `8216c84` (2026-10-05), 512-token prompt, 128 generated tokens, 5 repetitions, 20 s cool-down between tests. Speeds in tokens/s.

| Model | Backend | Threads | Prompt | Generation |
|---|---|---:|---:|---:|
| Qwen3-0.6B Q4_0 | CPU | 4 | 934 | 167 |
| Qwen3-0.6B Q4_0 | CPU + KleidiAI | 4 | 1002 | 166 |
| Qwen3-0.6B Q4_0 | CPU | 10 | 311 ± 69 | 129 ± 59 |
| Qwen3-0.6B Q4_0 | Metal | 4 | 2728 | 175 |
| Qwen3-1.7B Q4_0 | CPU | 4 | 354 | 64.7 |
| Qwen3-1.7B Q4_0 | CPU + KleidiAI | 4 | 390 | 63.6 |
| Qwen3-1.7B Q4_0 | CPU | 10 | 401 | 55.7 |
| Qwen3-1.7B Q4_0 | Metal | 4 | 946 | 78.3 |
| Qwen3-1.7B Q4_K_M | CPU | 4 | 224 | 58.9 |
| Qwen3-1.7B Q4_K_M | CPU | 10 | 301 | 53.8 |
| Qwen3-1.7B Q4_K_M | Metal | 4 | 893 | 74.8 |

"CPU + KleidiAI" is llama.cpp built with `-DGGML_CPU_KLEIDIAI=ON` (Arm's SME kernels).

### Memory bandwidth and the generation ceiling

Sequential read bandwidth from `membw`: 47 GB/s on 1 thread, 78 GB/s on 4, 110 GB/s on 10.

Ceiling = bandwidth / model file size. This is approximate: `membw` is a simple summing loop, so the true peak may be somewhat higher.

| Model | Size | Ceiling, 4 threads | Ceiling, 10 threads | llama.cpp CPU best | Share of 4-thread ceiling |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q4_0 | 382 MB | 205 | 289 | 167 | 81% |
| Qwen3-1.7B Q4_0 | 1057 MB | 74 | 104 | 64.7 | 87% |
| Qwen3-1.7B Q4_K_M | 1107 MB | 71 | 100 | 58.9 | 83% |

### What this means

- Generation on the performance cores is already close to the bandwidth limit, so better kernels alone can gain roughly 15-25% there.
- The efficiency cores add about 40% more bandwidth, but llama.cpp gets slower when given all 10 cores. Scheduling work across both core types in proportion to their speed is the largest generation opportunity at 4 bits.
- Prompt processing is compute-bound: Metal is 2.5-4x faster than CPU, and KleidiAI adds only about 10%. There is room for a better CPU path.
- Beyond that, fewer bits per weight is the remaining lever, as the roadmap assumes.

### brisk on the M4's CPU (October)

Idle machine, 20 s pause between runs (as llama-bench's --delay; the fanless Air throttles otherwise, and brisk's compute-heavier kernels suffer more from that than llama.cpp's), prompt = ~500 tokens, generation = 128 tokens from an almost empty context, medians of 5. llama.cpp CPU and Metal numbers are from the baseline runs on the same files. Tokens/s.

| File | Threads | brisk prompt | llama.cpp CPU | llama.cpp Metal | brisk generation | llama.cpp CPU | llama.cpp Metal |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B pure Q4_0 | 4 | 687 | 697 | 2845 | 178 | 189 | 198 |
| Qwen3-0.6B pure Q4_0 | 10 | 1043 | 882 | 2759 | 219 | 162 | 165 |
| Qwen3-1.7B pure Q4_0 | 4 | 269 | 347 | 1003 | 69 | 71 | 86 |
| Qwen3-1.7B pure Q4_0 | 10 | 376 | 426 | 1015 | 79 | 66 | 69 |
| Qwen3-1.7B Q4_K_M | 4 | 247 | 224 | 893 | 59 | 59 | 75 |
| Qwen3-1.7B Q4_K_M | 10 | 376 | 301 | 897 | 76 | 54 | 65 |
| Qwen3-1.7B Q4_0 (Q6_K embedding, Q4_1) | 4 | 269 | 353 | 946 | 63 | 65 | 78 |
| Qwen3-1.7B Q4_0 (Q6_K embedding, Q4_1) | 10 | 358 | 401 | 958 | 81 | 56 | 74 |
| Qwen3-0.6B Q4_0 (Q6_K embedding) | 4 | 644 | 934 | 2728 | 162 | 167 | 175 |
| Qwen3-0.6B Q4_0 (Q6_K embedding) | 10 | 844 | 311 | 2692 | 181 | 129 | 159 |
| BitNet 2B4T TQ2_0 (Q6_K embedding) | 4 | 209 | 139 | | 71 | 30 | |
| BitNet 2B4T TQ2_0 (Q6_K embedding) | 10 | 368 | 81 | | 99 | | |
| BitNet 2B4T TQ2_0 (Q4_0 embedding) | 4 | 240 | 130 | | 79 | 36 | |
| BitNet 2B4T TQ2_0 (Q4_0 embedding) | 10 | 365 | 125 | | 108 | 10 | |

Reading: generation is level with llama.cpp's CPU path at 4 threads (within 3-6%) and 18-45% ahead at 10, where it also passes Metal; prompt processing is 7-23% behind on Q4_0 at 4 threads, ahead on Q4_K_M, and ahead at 10 threads on the small model. All formats now use the four-row interleaved layouts with smmla tiles (Q4_0, Q4_K, Q6_K, TQ2_0) on CPUs with i8mm. Earlier tables in this file's history were measured without pauses and understated brisk, most of all on BitNet (35-40 then, 71-108 now).

Per token, the BitNet files read 0.72-0.81 GB, less than Qwen3-1.7B Q4_0 (0.97 GB) but not by the 3x the "0.4 GB" figure suggests, because the 128k-vocabulary output layer is a third of the bytes. Perplexity matches llama.cpp within 0.13%; the Llama 3 tokenizer matches on 2,117 test strings.

### Speculative decoding on the M4 (Phase 3)

Qwen3-1.7B pure Q4_0, 4 threads, greedy, output identical to plain decoding:

| Text | plain | draft = Qwen3-0.6B | lookup drafting |
|---|---:|---:|---:|
| fresh answer (200 tokens) | 70.5 | 42.1 (55% of guesses accepted) | 44.0 (12%) |
| "repeat the text above" (200 tokens) | 56.9 | | 107 (5 guesses), 135 (12 guesses), 99% accepted |

A draft one third the target's cost loses more than it saves; lookup drafting is free and wins only where the output repeats the context.

### Metal backend on the M4 (Phase 5)

`--gpu --warmup` against `llama-bench` (which also warms up), run alternately on the same files with 15-20 s pauses, medians of 3. Prompt = 497 tokens (llama-bench: 512); generation = 64 tokens from an almost empty context. Tokens/s.

| File | brisk GPU prompt | llama.cpp Metal | brisk GPU generation | llama.cpp Metal |
|---|---|---|---|---|
| Qwen3-0.6B Q4_0 | 2615 | 2825 | 183 | 198 |
| Qwen3-1.7B Q4_0 | 940 | 1034 | 89.6 | 88.4 |

Generation after a 497-token prompt (context the `tg64` numbers do not have): 80 tokens/s on the 1.7B.

Where the time goes on the 1.7B prompt (GPU time of the batch, 0.53 s):

- The tiled matmul takes about 0.47 s at 2.8-3.0 TFLOPS: 85-90% of the 3.25 TFLOPS that a register-only `simdgroup_multiply_accumulate` loop reaches on this GPU (`bench/metal_bench`; llama.cpp's own matmul measures 2.6 TFLOPS in its `test-backend-ops perf`).
- Attention is 0.03 s; the rest is small. So the 9% gap to llama.cpp on prompt processing is not in the matmul kernel but spread over the remaining passes and launch gaps.
- In generation the layer gemvs read the weights at ~90 GB/s and the large output matrix at 117 GB/s (of 120 measured by `membw`), so the per-layer dispatches are what costs; the 0.6B, with its smaller matrices, loses more to that.
- First-run numbers are 10-15% lower than warmed ones: the GPU clock ramps and the mapped weights are touched for the first time.

#### BitNet b1.58 2B4T on the GPU

The TQ2_0 file (e4: Q4_0 embedding and output) with `--gpu`, paced as above, medians of 3, against llama.cpp's Metal backend, which does have TQ2_0 kernels, and brisk's own CPU path. Tokens/s.

| | prompt (498 / 512 tokens) | generation (64, short context) |
|---|---:|---:|
| brisk GPU | 634 | 93 |
| llama.cpp Metal | 655 | 84 |
| brisk CPU, 4 / 10 threads | | 67 / 102 |

Perplexity on the GPU matches the pin to 0.02% through the tile (batches) and 0.19% through the gemv (`BRISK_EVAL_CHUNK=1`, the half-precision decode's rounding).

How the ternary gemv got from 42 to 90 GB/s, measured in isolation on the 6912x2560 gate matrix (`metal_gemv_tq2_0_seconds`):

| Kernel | GB/s |
|---|---|
| the first: two rows per simdgroup, a quarter block per lane, integer shift-and-mask decode | 42 |
| llama.cpp's float decode (`floor(v / 4^l)` of the byte with telescoped activation coefficients) alone | 50 |
| llama.cpp's structure: four rows per simdgroup, two simdgroups per threadgroup, four blocks in flight with eight lanes each, coefficients shared across the rows (generation parity with llama.cpp) | 77-82 |
| the same kernel with the decode removed (so the decode was the remaining cost) | 121-131 |
| the decode in half precision, eight rows per simdgroup | 86-91 |

- The half decode is exact for bytes and their floor divisions; the coefficients are scaled by 1/64 to stay in range, since the first attempt overflowed to inf on a long generation while the 64-token perplexity check passed.
- Vectorising the float decode across the lane's four bytes changed nothing (the compiler had done it), and eight rows without the half decode was slower than four.

#### Llama 3.2 and Qwen2.5 (Phase 6)

bartowski's Q4_K_M files (Q4_K with Q6_K attention V and output), idle machine, 12-15 s pauses, two runs each shown; llama.cpp CPU at 4 threads and Metal from `llama-bench` alongside. Prompt = 497 tokens (llama-bench: 512), generation = 64 tokens from an almost empty context. Tokens/s.

| | brisk CPU 4 threads | llama.cpp CPU 4 threads | brisk GPU | llama.cpp Metal |
|---|---:|---:|---:|---:|
| Llama-3.2-1B-Instruct, prompt | 352-396 | 321 | 1160 | 1370 |
| Llama-3.2-1B-Instruct, generation | 82-84 | 86 | 94-101 | 104 |
| Qwen2.5-1.5B-Instruct, prompt | 257-289 | 285 | 813-846 | 981 |
| Qwen2.5-1.5B-Instruct, generation | 66 | 68 | 72-77 | 83 |

On the CPU the new families land where Qwen3 did: generation within 3-5% of llama.cpp at 4 threads (both at the bandwidth ceiling), prompt processing level to 20% ahead.

The GPU numbers above were the first K-quant kernels, 14-15% behind llama.cpp Metal on prompts and 7-13% on generation. Two changes since:

1. The tile's K-quant staging now produces exactly the thread's 16 values in half (it dequantised a whole 32-value sub-block in float and kept half). That took the Q4_K tile from 2523 to 3013 GFLOPS in isolation (Q4_0: 3030) and Q6_K from 2141 to 2792.
2. The Q4_K gemv applies the sub-block's scale and minimum once per sub-block (sum of q x and sum of x) instead of per value, since it was ALU-bound (slower per byte than Q6_K).

After them, paced: Llama-3.2-1B prompt 1331 (llama.cpp Metal 1370), generation 99-101 (104); Qwen2.5-1.5B prompt 900-985 (981), generation 76.5 (83).

Qwen2.5's remaining gap is in its small projections (q/k/v and o at 1536 columns, where the gemv reaches only 40-85 GB/s against 90+ on the large ones; a 256-row V matrix is 32 threadgroups) and would need a different split of the work for small matrices.

#### Gemma 3 1B (Phase 6)

gemma-3-1b-it, pure Q4_0 made from bartowski's bf16 with `llama-quantize --pure` (the Q4_K_M downloads use Q5_0 and Q8_0, because the 1152-wide embedding is not a multiple of 256, and brisk has neither). Same conditions as the table above. Tokens/s.

| | brisk CPU 4 threads | llama.cpp CPU 4 threads | brisk GPU | llama.cpp Metal |
|---|---:|---:|---:|---:|
| prompt | 483-562 | 684 | 1700 | 1924 |
| generation | 104 | 117 | 102-106 | 127 |

Those were the first numbers: correct (tokenizer identical on 2,160 strings; perplexity within 0.8% of llama.cpp on the CPU and 0.3% of that on the GPU; greedy output identical to llama.cpp on every test prompt with the F32 file) but 10-20% behind llama.cpp in every cell. Profiling found two causes, neither the attention:

- **The CPU's GELU gate** was a scalar `std::tanh` loop costing 1.2 ms of a 9.6 ms token, now a NEON loop on the polynomial exp (SiLU got the same).
- **The GPU's Q4_0 gemv** reached only 70 GB/s on Gemma's 1152-column matrices, whose 36 blocks per row left most lanes idle on the second pass. It is now structured after llama.cpp's `mul_vec_q_n_f32`: four rows per simdgroup, 16 blocks in flight with two lanes per block, and no nibble shifts (the packed 16-bit words are masked and multiplied by activations pre-divided by 1, 256, 16 and 4096, the -8 offset folded into their sum). In isolation it reads Gemma's matrices at 104-119 GB/s (from 92-94 on the large ones, 69 on q) and Qwen's at 108 (from 90).
- Gemma's post-norm residual add and the following pre-norm share one kernel pass (two dispatches fewer per layer; no measurable change on its own).

After those, paced:

| | brisk CPU 4 threads | llama.cpp CPU 4 threads | brisk GPU | llama.cpp Metal |
|---|---:|---:|---:|---:|
| prompt | 653-660 | 684 | 1811-1817 | 1924 |
| generation | 118-130 | 117 | 121-134 | 127 |

Level with llama.cpp on three of the four cells and 4-6% behind on prompts. The faster gemv also moved Llama-3.2-1B's GPU generation to 103-104 (llama.cpp 104) and left Qwen3-1.7B's at 88-89.

The stock Q4_K_M download (bartowski; 117 Q5_0 and 14 Q8_0 tensors among the Q4_K/Q6_K ones, including a Q8_0 embedding) runs since Q5_0 and Q8_0 weights were added: perplexity 44.63 against llama.cpp's 44.70 on a 1,650-token text (0.15%; the GPU 1.0% lower, its float activations again), pinned.

- **GPU:** close (prompt 1620-1673 vs llama.cpp Metal's 1763, generation 74-83 vs 97).
- **CPU:** the first Q5_0 and Q8_0 kernels were the plain per-row ones (prompt 106-118 tokens/s against llama.cpp's 596 at 4 threads, generation 64-66 vs 73). Two steps since:
  1. the plain 4x4 smmla tile that Q4_0 had before its repacked layout now serves Q5_0 and Q8_0 too (prompt 255-277);
  2. Q5_0 got its own four-row interleaved layout, Q5_0x4, repacked at load like Q4_0x4, with the fifth bits stored four bytes per nibble vector so the usmmla tile recovers them with a table lookup and a bit test (prompt 408-482, generation 81).
- Single-thread, one 6912x1152 matrix at 64 tokens: Q4_0x4 299 GFLOPS, Q5_0x4 218, plain Q5_0 107, plain Q8_0 211. The Q5_0x4 shortfall is the fifth-bit unpack (about 40 vector ops per block against 8 for Q4_0x4).
- Q8_0 is only the embedding and the attention V in this file, so it keeps the plain tile.

One GPU bug found on the way: Metal's fast-math `tanh` returns NaN for large arguments (its exp overflows), so the GELU epilogue clamps the argument; the CPU's std::tanh had hidden it.

#### Gemma 4 E2B (Phase 6)

ggml-org's gemma-4-E2B-it Q4_0 (4.6B parameters in the file, 2.3B effective: half is the per-layer embedding table, of which a token reads one row). Same conditions as the tables above; the GPU prompt figure is with `--warmup` (the first pass over this model pages in 2.9 GB of mmap, 0.25 s on top of a 0.75 s batch).

| | brisk CPU 4 threads | llama.cpp CPU 4 threads | brisk GPU | llama.cpp Metal |
|---|---:|---:|---:|---:|
| prompt | 168-219 | 182 | 609-629 | 719 |
| generation | 42.5 | 41.8 | 50-55 | 54.5 |

Tokenizer identical to llama.cpp on 2,178 strings; CPU perplexity 128.85 against llama.cpp's 127.78 on the 1,650-token text (0.8%) and 5.094 against 5.075 on the 512-token one, which between them exercise the 512-token windows, the K/V-sharing layers and the 512-wide global heads; GPU 130.3 and 5.088 (float activations, as with the other models).

Where the GPU's 18.3 ms per token goes (profiled per kernel class): gate/up 6.4, output 4.2 (the tied Q8_0 embedding, 430 MB at 102 GB/s), down 3.4, q/kv 1.3, o 1.3, attention 0.55, per-layer embeddings 0.5, rope 0.35. The 1536-row matrices (down, o) stream at 87-94 GB/s against 104-114 for the taller ones: 1536 rows is 384 simdgroups at 4 rows each, too few to hide latency, and halving the rows per simdgroup made it worse rather than better. The softcap moved from the CPU (262,144 `tanh` calls between batches, about 1 ms) to a kernel. The bandwidth floor at 110 GB/s would be ~15 ms (65 tokens/s); both engines sit at ~18.

#### Phase 7 families on the Mac (2026-10-23)

Same conditions as the tables above (`--warmup` prompts, 64-token generation, llama-bench alongside; single runs on an idle machine, so +-3%). Tokens/s, brisk / llama.cpp.

| File | CPU 4 threads prompt | CPU generation | GPU prompt | GPU generation |
|---|---:|---:|---:|---:|
| SmolLM2-1.7B Q4_K_M | 207 / 199 | 62 / 63 | 759 / 816 | 84 / 82 |
| Llama-3.2-3B Q4_K_M | 119 / 102 | 33 / 31 | 443 / 365 | 46 / 40 |
| Phi-4-mini Q4_K_M | 93 / 89 | 28 / 29 | 401 / 398 | 35-36 / 36 |
| LFM2-1.2B Q4_0 | 405 / 462 | 100 / 100 | 1283 / 1372 | 128 / 128 |
| Qwen3-1.7B Q4_K_M (for reference) | | | | 75-77 / 78 |

The GPU generation column is after a rewrite of the Q4_K gemv in the layout of llama.cpp's `mul_mv_q4_K`: four blocks in flight per simdgroup with eight lanes per block, each lane taking 8-value slices from four places in the block so the nibbles are never shifted (the activations are pre-divided by 256 and 16, as in the Q4_0 kernel), and the sub-block scales read as 16-bit words.

- In the standalone harness that took the Q4_K gemv from 85-95 GB/s to 101-116, level with Q4_0. In the models it was worth 8-12% on generation for the Q4_K_M files (SmolLM2 75 to 84, Llama 3B 44 to 46, Qwen3-1.7B Q4_K_M 70 to 76).
- Two things that did not help, measured in the same harness with interleaved runs:
  - four rows per simdgroup for the K-quant gemv (5% slower than two, more registers and fewer simdgroups);
  - the same llama.cpp-style layout for Q6_K (93-98 GB/s either way; Q6_K's sixteen scales per block cost the same however the lanes are arranged).
- Q5_K stays at ~80 GB/s on the old layout; it is 14% of Phi's bytes. (Tried on 2026-10-26: the same layout with the fifth bits added per element from the qh words ran at 74 GB/s against the old path's 79 in interleaved runs — the bit extraction costs more than the layout saves — and was dropped.)
- The remaining prompt-side gap on the small models (LFM2, SmolLM2: 7%) is the tile path's known 4-9%.

#### Speculative decoding on the GPU

Qwen3-1.7B pure Q4_0, `--gpu`, greedy, lookup (n-gram) drafting, output identical to plain decoding. The Speculator now backs off after a round with no accepted guess (plain single-token rounds, doubling up to 32, halved again on success), which is what keeps the fresh-answer penalty bounded.

| Text | plain | lookup, 5 guesses | 12 guesses | 24 guesses |
|---|---:|---:|---:|---:|
| fresh answer (200 tokens) | 80-90 | 59 (was 42 before the back-off) | | |
| "repeat the text above" (200 tokens) | 78 | 113 | 125 | 234 (99% accepted) |

For comparison the CPU at 4 threads: fresh 68 plain / 54 with lookup; repeat 163 at 12 guesses.

- The GPU gains more at long drafts (one 25-token verify costs about two single tokens) and less at short ones, because a verify batch of n tokens costs about 0.7 n single tokens on the GPU against about 0.4 n on the CPU: the gemv reads the weights once per activation row.
- Five kernels were tried to read them once per batch instead, and every one was slower than the plain gemv, including at a single token:
  - accumulating all rows in one simdgroup;
  - one simdgroup per row sharing a threadgroup;
  - an 8-row simdgroup-matrix kernel in three layouts, with transposed activations and staged slices;
  - paired aligned block loads.
- On this GPU the extra registers or threadgroup memory cut the resident simdgroups faster than the saved traffic paid back.
- llama.cpp's `mul_mv_mma` kernel solves the same problem, so a working design exists; it was not reached here.

Measured along the way: a 128x64 tile with 8 simdgroups ran 3x slower (register pressure), as did unrolling the gemv's block loop; halving threadgroup memory per tile changed nothing; block-major 8x8 operand layouts with contiguous `simdgroup_load`s gave +8%; fusing the residual adds and SiLU gate into the matmul epilogues and writing half activations from the producers gave +5%; splitting a single token's attention over position chunks took long-context generation from 68 to 80 tokens/s. A `uint` load at a 2-byte-aligned address inside an 18-byte Q4_0 block is silently rounded down to 4 bytes on this GPU; `metal_test` exists because of it.

## Raspberry Pi 4

### The board (4 GB, Cortex-A72 x4, Debian 13, 64-bit) and its temperature

Thermal note: the board got a heat sink on 2026-11-03. Since then four minutes of 4-thread generation plateau at 74-76 C with the clock steady at 1500 MHz and no throttling (idle 44 C); before it, long runs reached 80-83 C and throttled, so the numbers below taken over several minutes (llama-bench passes in particular) may be a few percent low.

### Pi, all families (2026-11-04, steady state after the heat sink)

Every file brisk runs on the Pi, with the current engine, measured for the first time without thermal throttling: each run (every brisk repetition and each llama-bench pass) waited for the SoC to drop below 55 C, and the row's end temperature and `vcgencmd get_throttled` were recorded (62-66 C, soft limit never active). brisk: medians of 3 (`prompt512.txt` for the prompt, 32 generated tokens), 4 threads; llama.cpp `8216c84`: `llama-bench -p 512 -n 32 -t 4 -r 1`, pp512 and tg32 as separate passes. Raw rows in `bench/results/pi_sweep_20261104.tsv`. Tokens/s.

| File | brisk prompt | llama.cpp prompt | brisk generation | llama.cpp generation |
|---|---:|---:|---:|---:|
| Qwen3-0.6B pure Q4_0 | 30.6 | 18.9 | 10.6 | 10.1 |
| Qwen3-0.6B Q4_0 | 29.8 | 19.0 | 9.6 | 9.3 |
| Qwen3-1.7B pure Q4_0 | 11.0 | 6.7 | 3.7 | 3.7 |
| Qwen3-1.7B Q4_0 | 10.6 | 6.7 | 3.4 | 3.4 |
| Qwen3-1.7B Q4_K_M | 8.6 | 7.0 | 3.3 | 3.2 |
| BitNet 2B4T TQ2_0 (e4) | 8.6 | 8.0 | 4.8 | 4.8 |
| BitNet 2B4T TQ2_0 | 8.6 | 8.0 | 4.4 | 4.4 |
| Llama-3.2-1B Q4_K_M | 12.7 | 10.8 | 4.5 | 4.5 |
| Llama-3.2-3B Q4_K_M | 4.3 | 3.4 | 1.8 | 1.8 |
| Qwen2.5-1.5B Q4_K_M | 9.3 | 7.6 | 3.7 | 3.6 |
| DeepSeek-R1-Distill-Qwen 1.5B Q4_K_M | 9.2 | 7.6 | 3.7 | 3.7 |
| SmolLM2-1.7B Q4_K_M | 7.5 | 6.3 | 3.4 | 3.3 |
| Gemma-3-1B pure Q4_0 | 21.8 | 13.1 | 6.2 | 6.2 |
| Gemma-3-1B Q4_K_M | 16.3 | 11.1 | 4.5 | 4.4 |
| LFM2-1.2B Q4_0 | 15.6 | 9.7 | 5.2 | 5.1 |
| Gemma-4-E2B Q4_0 | 7.3 | 4.5 | 2.3 | 2.3 |
| SmolLM3-3B Q4_K_M | 4.3 | 3.3 | 1.9 | 1.9 |
| Qwen3.5-0.8B Q4_0 | 23.1 | 15.1 | 5.8 | 5.3 |

Generation is level: both engines at the memory-bandwidth ceiling, within 2% on every file (brisk +5% on the 0.6B, where the per-token overhead outside the matmuls is the larger share). Prompt processing: brisk is 1.2-1.7x llama.cpp on every file (BitNet 1.08x through the lookup-table kernel). The 2026-10-24 table below this one was taken without the heat sink: llama.cpp's generation numbers there (0.1-0.4 lower per file) and its prompt numbers (up to 15% lower) were throttled during its longer passes, which is where the earlier "generation 2-9% ahead" came from.

#### The 2026-10-24 table (before the heat sink; llama.cpp's runs throttled)

Pi, all families (2026-10-24, brisk `03a337a`)

Every file brisk runs on the Pi, with the current engine (half-precision K/V cache, banded Q5_0/Q8_0 kernels, the Phase 7 families):

- **brisk:** `bench/run_brisk_bench.sh`, 4 threads, medians of 3 (`raspberrypi-brisk-03a337a.md`).
- **llama.cpp:** `8216c84` by `run_llama_bench.sh` on the same files (`raspberrypi-llama.cpp-8216c84-2026-10-24.md`).
- Prompt = 492-513 tokens; generation = 128 tokens. Tokens/s; in brackets the earlier number where there is one (18 October, or for the Q4_K_M files the figure before the wide Q4_K kernel the same evening, `raspberrypi-brisk-f18813e-kquant.md`).
- The Pi reached 77 C and its soft throttle (`0xe0000`) during the brisk run and 57 C during llama-bench, so brisk's prompt numbers are, if anything, pessimistic.

| File | brisk prompt | llama.cpp prompt | brisk generation | llama.cpp generation |
|---|---:|---:|---:|---:|
| Qwen3-0.6B pure Q4_0 | 30.6 (30.1) | 18.0 | 10.6 (10.3) | 9.8 |
| Qwen3-1.7B pure Q4_0 | 11.0 (10.9) | 5.7 | 3.6 (3.6) | 3.4 |
| BitNet 2B4T TQ2_0 (e4) | 8.5 (6.0) | 7.2 | 4.6 (4.8) | 4.4 |
| Llama-3.2-1B Q4_K_M | 12.6 (10.5) | 8.6 | 4.6 (4.5) | 4.3 |
| Llama-3.2-3B Q4_K_M | 3.8 (3.2) | 2.8 | 1.8 | 1.7 |
| Qwen2.5-1.5B Q4_K_M | 9.1 (7.3) | 6.0 | 3.7 (3.5) | 3.4 |
| DeepSeek-R1-Distill-Qwen 1.5B Q4_K_M | 9.0 (7.3) | 6.0 | 3.7 | 3.4 |
| SmolLM2-1.7B Q4_K_M | 7.0 (5.8) | 4.9 | 3.4 | 3.2 |
| Gemma-3-1B pure Q4_0 | 21.5 (21.5) | 11.4 | 6.2 (6.1) | 5.9 |
| Gemma-3-1B Q4_K_M | 16.0 (8.2) | 9.4 | 4.4 (4.2) | 4.3 |
| LFM2-1.2B Q4_0 | 15.5 (15.4) | 8.0 | 5.2 (5.2) | 4.9 |
| Gemma-4-E2B Q4_0 | 7.1 (6.9) | 3.7 | 2.2 (2.2) | 2.1 |
| SmolLM3-3B Q4_K_M | 3.9 | 3.1 | 1.9 | 1.8 |

- **Generation** is at the bandwidth ceiling on both engines, and brisk is 2-9% ahead on every file (the half-precision cache changed nothing measurable at these context lengths).
- **Prompt processing:** brisk is 1.2-1.9x llama.cpp on every file:
  - BitNet included since 2026-10-25 (8.5 against 7.2, from 6.0 with the vmull kernel), through a lookup-table ternary kernel with 7-bit activations (see the roadmap's note; its bracketed figure is the vmull kernel's);
  - the Q4_0 files at 1.7-1.9x, the K-quant files at 1.2x;
  - the Q4_K_M Gemma 3 at 1.7x since its Q5_0/Q8_0 tensors took the banded kernel (8.2 to 16.2).
- **The Q4_K_M files' prompt rates** rose 20-25% the same day from a rewrite of the baseline-NEON Q4_K kernel: a sub-block's 32 products summed in 16-bit lanes and scaled once, the block's scales hoisted out of the token loop, the minimums term vectorised. `bench/kquant_bench` puts it at 3.73 GMAC/s per core, from 2.79, against Q4_0's 4.56 and Q6_K's 3.0; the K-quant files are now 1.3-1.5x llama.cpp on prompts.
- **Limits:** the 3B Llama at 1.9 GB per token is the slowest usable file here (1.8 tokens/s); the 2.8 GB Gemma 4 E2B needs `--ctx 1024` to fit beside the OS.

Same llama.cpp commit `8216c84`, CPU only, 4 threads, 5 repetitions, 20 s cool-down. Speeds in tokens/s.

| Model | Prompt | Generation |
|---|---:|---:|
| Qwen3-0.6B Q4_0 | 19.5 | 9.16 |
| Qwen3-1.7B Q4_0 | 6.57 | 3.36 |
| Qwen3-1.7B Q4_K_M | 6.04 | 3.25 |

The firmware reported `throttled=0xe0000` after the run (frequency capping and the soft temperature limit occurred during it; 67 C at the end), so prompt-processing numbers may be slightly pessimistic. Generation is bandwidth-bound and unaffected by the clock.

### Memory bandwidth and the generation ceiling

Sequential read bandwidth from `membw`: 4.3 GB/s on 1 thread, and no higher with 2, 3 or 4 threads (4.3, 4.1, 4.0). A single core saturates the memory.

| Model | Size | Ceiling | llama.cpp | Share of ceiling |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q4_0 | 382 MB | 11.3 | 9.16 | 81% |
| Qwen3-1.7B Q4_0 | 1057 MB | 4.1 | 3.36 | 83% |
| Qwen3-1.7B Q4_K_M | 1107 MB | 3.9 | 3.25 | 83% |

### brisk on the Pi (Phase 2)

Same files and settings, 4 threads. Prompt = ~500-token prompt; generation = 128 tokens from an almost empty context. llama.cpp numbers for the pure files are from `raspberrypi-llama.cpp-8216c84-pure.md`.

| Model | brisk prompt | llama.cpp prompt | brisk generation | llama.cpp generation |
|---|---:|---:|---:|---:|
| Qwen3-0.6B pure Q4_0 | 19.4 | 19.0 | 9.9 | 9.7 |
| Qwen3-1.7B pure Q4_0 | 11.0 | 5.8 | 3.7 | 3.3 |
| BitNet 2B4T TQ2_0 (Q4_0 embedding) | 6.0 | 8.3 | 4.6 | 4.7 |

The 1.7B and BitNet prompt rates are single runs after the batched kernels were blocked by row bands and the K/V cache made head-major (2026-10-14); the 0.6B row predates that. Before those changes the 1.7B prompt rate was 6.6.
| Qwen3-0.6B Q4_0 (Q6_K embedding) | | 19.5 | 8.8 | 9.2 |
| Qwen3-1.7B Q4_0 (Q6_K embedding) | | 6.6 | 3.4 | 3.4 |
| Qwen3-1.7B Q4_K_M | | 6.0 | 3.4 | 3.3 |

The Pi reached 82 C and its soft temperature limit during this run, so the prompt numbers may be slightly pessimistic.

### BitNet b1.58 2B4T on the Pi (Phase 3)

Same files as on the Mac, 4 threads, short runs (the Pi reaches its soft temperature limit during longer ones).

| File | brisk generation | llama.cpp generation |
|---|---:|---:|
| TQ2_0 + Q6_K embedding (0.81 GB/token) | 4.3 | |
| TQ2_0 + Q4_0 embedding (0.72 GB/token) | 4.6 | 4.7 |

For comparison Qwen3-1.7B Q4_0 (0.97 GB/token) generates at 3.6. The bandwidth ceiling for the 0.72 GB file is 6.0 tokens/s; the ternary kernel is also close to compute-bound on the A72 (about 3 multiply-adds per instruction), so cutting bytes further would need a lookup-table kernel to pay off.

### Phase 6 on the Pi (2026-10-18, brisk `e2222df`)

Every family, with the current kernels (batched Q4_0x4/Q5_0x4/Q8_0 paths, NEON GELU, Gemma 4's CPU path). brisk: `bench/run_brisk_bench.sh`, 3 repetitions, 4 threads, medians (`raspberrypi-brisk-e2222df.md`); llama.cpp `8216c84`: `run_llama_bench.sh`, same files (`raspberrypi-llama.cpp-8216c84-phase6.md`). Prompt = 492-512 tokens; generation = 128 tokens. Tokens/s. The Pi reached 80 C during the brisk run (`throttled=0xe0000`), 65 C during llama-bench.

| Model | brisk prompt | llama.cpp prompt | brisk generation | llama.cpp generation |
|---|---:|---:|---:|---:|
| Qwen3-0.6B pure Q4_0 | 30.1 | 18.9 | 10.3 | 9.8 |
| Qwen3-1.7B pure Q4_0 | 10.9 | 5.8 | 3.6 | 3.4 |
| BitNet 2B4T TQ2_0 (e4) | 5.9 | 7.4 | 4.7 | 4.5 |
| Llama-3.2-1B Q4_K_M | 10.2 | 8.5 | 4.5 | 4.2 |
| Qwen2.5-1.5B Q4_K_M | 7.3 | 6.0 | 3.5 | 3.4 |
| Gemma-3-1B pure Q4_0 | 21.5 | 11.1 | 6.1 | 5.8 |
| Gemma-3-1B Q4_K_M | 8.2 → 16.3 | 9.5 | 4.2 → 4.6 | 4.2 |
| Gemma-4-E2B Q4_0 | 6.9 | 3.7 | 2.2 | 2.1 |

- **Prompt processing** is where the Pi differs from the Mac: brisk's Q4_0 batched kernels are 1.6-1.9x llama.cpp on every pure Q4_0 file (and 1.9x on Gemma 4, whose Q4_0 weights take the same path), and 1.2x on the Q4_K_M Llama and Qwen2.5 files.
- **The two it lost on:**
  - BitNet (0.8x; the ternary kernel is compute-bound on the A72 and has no batched layout);
  - the Q4_K_M Gemma 3 (0.86x), whose Q5_0 and Q8_0 tensors went through row-by-row NEON kernels (the Q5_0x4 repack and i8mm paths that closed this gap on the Mac need `dotprod`/`i8mm`, which the A72 lacks).
- **The second was fixed the same evening** by routing Q5_0 and Q8_0 through the banded Q4_0 batched kernel (`matmul_any`: each block unpacked once for four tokens, eight rows per band): the Pi went from 8.2 to 16.3 tokens/s on that file (1.7x llama.cpp; the arrow in the table), and the Mac's `neon` and `dotprod` kernel sets doubled on it too (84 → 163, 100 → 209), which matters for non-i8mm phones.
- **Generation** is at the bandwidth ceiling on both engines; brisk is 0-5% ahead everywhere except the Q4_K_M Gemma 3 (level).
- Gemma 4 reads 1.5 GB per token for its 2.2 tokens/s: 3.3 GB/s of the 4.3 available, with 3.5 GB of RAM to hold a 2.8 GB file.

### Phase 7 on the Pi (2026-10-21)

LFM2-1.2B Q4_0 (Liquid's file; 0.7 GB), the family picked for the Pi: brisk 15.4 / 5.2 tokens/s (prompt / generation, 4 threads, medians of 3) against llama.cpp `8216c84`'s 9.1 / 5.1. Generation sits at the bandwidth ceiling for a 0.7 GB file as the others do; the prompt rate is 1.7x, the batched Q4_0 kernels again. Its ten convolution layers cost little: the conv itself is three multiply-adds per channel per token. Not benchmarked on the Mac yet (it runs there at 140 tokens/s on the CPU and 130 on the GPU for generation, from single runs). Phi-4-mini was not tried on the Pi: 2.5 GB of weights plus the repacked copies would not leave room in 4 GB.

### What this means

- Generation is bandwidth-bound, as the user's earlier benchmarks also showed. Better kernels on the same file can gain at most about 20%.
- The only large lever is bytes per token: fewer bits per weight (a 0.4 GB BitNet model has a ceiling near 10 tokens/s, three times Qwen3-1.7B at 4 bits) and skipping most of the output layer.
- Prompt processing is compute-bound here (19.5 tokens/s on the 0.6B against a 11.3 tokens/s generation ceiling means weights are reused across the batch), so kernel work still matters for prompts.
