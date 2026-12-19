# Muse Glimmer 1.5 30B (INT4-Q4_K) on the MacBook Air M4 GPU, 2026-12-19

brisk (rust/target/release/brisk generate --gpu, -f the rendered chat prompt, -n 300 --no-stop; --draft none or the DFlash-2 drafter), llama.cpp e922afc6 (llama-completion --ignore-eos --temp 0; llama-speculative-simple --spec-type draft-dflash2 --spec-draft-n-max 7), alternating, 60 s pauses; muse-inference 0.1.0rc5 (serve --dflash / --no-dflash, the same user message, max_tokens 300, temperature 0, reasoning_effort xhigh, timed on a repeated request with the prompt cached). Paths shortened.

```

=== 2026-12-18 23:55:37 code answer, 300 tokens, greedy, reps=3
brisk plain rep0: 5.6 
brisk dflash rep0: 8.9 221 of 560 guesses accepted
llama plain rep0: 5.92 
llama dflash rep0: 11.528 accept 39.820%
brisk dflash rep1: 8.1 221 of 560 guesses accepted
llama plain rep1: 5.97 
llama dflash rep1: 11.49 accept 39.820%
brisk plain rep1: 5.2 
llama plain rep2: 6.09 
llama dflash rep2: 12.549 accept 39.820%
brisk plain rep2: 6.0 
brisk dflash rep2: 9.5 221 of 560 guesses accepted
SUMMARY brisk plain: median 5.6 runs [5.6, 5.2, 6.0]
SUMMARY brisk dflash: median 8.9 runs [8.9, 8.1, 9.5]
SUMMARY llama plain: median 5.97 runs [5.92, 5.97, 6.09]
SUMMARY llama dflash: median 11.528 runs [11.528, 11.49, 12.549]

== --dflash
300 tokens in 19.5 s = 15.36 tokens/s (cached prompt tokens 173)
300 tokens in 19.4 s = 15.47 tokens/s (cached prompt tokens 173)
300 tokens in 19.4 s = 15.48 tokens/s (cached prompt tokens 173)
== --no-dflash
300 tokens in 47.8 s = 6.28 tokens/s (cached prompt tokens 173)
300 tokens in 47.8 s = 6.27 tokens/s (cached prompt tokens 173)
300 tokens in 47.9 s = 6.26 tokens/s (cached prompt tokens 173)

=== 2026-12-19 13:25:30 code answer, 300 tokens, greedy, reps=3
brisk plain rep0: 6.1 
brisk dflash rep0: 13.1 221 of 560 guesses accepted
llama plain rep0: 6.59 
llama dflash rep0: 12.768 accept 39.820%
brisk dflash rep1: 13.1 221 of 560 guesses accepted
llama plain rep1: 6.62 
llama dflash rep1: 12.784 accept 39.820%
brisk plain rep1: 6.0 
llama plain rep2: 6.6 
llama dflash rep2: 12.731 accept 39.820%
brisk plain rep2: 6.0 
brisk dflash rep2: 13.0 221 of 560 guesses accepted
SUMMARY brisk plain: median 6.0 runs [6.1, 6.0, 6.0]
SUMMARY brisk dflash: median 13.1 runs [13.1, 13.1, 13.0]
SUMMARY llama plain: median 6.6 runs [6.59, 6.62, 6.6]
SUMMARY llama dflash: median 12.768 runs [12.768, 12.784, 12.731]
(the run above with matmul_mm8_q4k)
```
