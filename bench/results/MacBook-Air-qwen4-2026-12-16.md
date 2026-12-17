# Qwen4-35B-A3B Q4_K_M, MacBook Air M4 GPU (2026-12-16): brisk 517cd72, llama.cpp 230c2d5d (old) and e31e6819 (new)

bench.py harness (after the 2026-12-08 one): engines alternate in each round, 20 s pauses, caffeinate -dims; tokens/s. brisk's plain items with --draft none; depth: a 4,098-token prefix of bench/long4872.txt (llama-bench -d 4096). Paths shortened.

```
=== 2026-12-16 15:59:08 reps=3 items=['gpu_pp', 'gpu_tg', 'gpu_d4096', 'gpu_mtp_code', 'gpu_mtp_once'] engines=[('brisk', 'brisk', 'q4b/brisk'), ('llama', 'old', 'baselines/llama.cpp/build/bin'), ('llama', 'new', 'llama-new/build/bin')]
gpu_pp brisk rep0: 294.8 (8s) 
gpu_pp old rep0: 319.257726 (13s) 
gpu_pp new rep0: 343.252419 (4s) 
gpu_pp old rep1: 342.838451 (4s) 
gpu_pp new rep1: 344.380923 (4s) 
gpu_pp brisk rep1: 296.0 (8s) 
gpu_pp new rep2: 320.327861 (13s) 
gpu_pp brisk rep2: 295.6 (11s) 
gpu_pp old rep2: 320.338015 (13s) 
SUMMARY gpu_pp brisk: median 295.6 runs [294.8, 296.0, 295.6] 
SUMMARY gpu_pp old: median 320.338015 runs [319.257726, 342.838451, 320.338015] 
SUMMARY gpu_pp new: median 343.252419 runs [343.252419, 344.380923, 320.327861] 
gpu_tg brisk rep0: 25.1 (10s) 
gpu_tg old rep0: 24.78739 (15s) 
gpu_tg new rep0: 24.829972 (6s) 
gpu_tg old rep1: 24.940868 (6s) 
gpu_tg new rep1: 24.543005 (6s) 
gpu_tg brisk rep1: 24.9 (11s) 
gpu_tg new rep2: 24.351987 (15s) 
gpu_tg brisk rep2: 25.2 (10s) 
gpu_tg old rep2: 24.554453 (15s) 
SUMMARY gpu_tg brisk: median 25.1 runs [25.1, 24.9, 25.2] 
SUMMARY gpu_tg old: median 24.78739 runs [24.78739, 24.940868, 24.554453] 
SUMMARY gpu_tg new: median 24.543005 runs [24.829972, 24.543005, 24.351987] 
gpu_d4096 brisk rep0: 23.1 (28s) 
gpu_d4096 old rep0: 24.124851 (28s) 
gpu_d4096 new rep0: 23.139793 (17s) 
gpu_d4096 old rep1: 24.259256 (18s) 
gpu_d4096 new rep1: 24.016906 (17s) 
gpu_d4096 brisk rep1: 22.7 (25s) 
gpu_d4096 new rep2: 24.074345 (27s) 
gpu_d4096 brisk rep2: 23.2 (25s) 
gpu_d4096 old rep2: 23.631075 (27s) 
SUMMARY gpu_d4096 brisk: median 23.1 runs [23.1, 22.7, 23.2] 
SUMMARY gpu_d4096 old: median 24.124851 runs [24.124851, 24.259256, 23.631075] 
SUMMARY gpu_d4096 new: median 24.016906 runs [23.139793, 24.016906, 24.074345] 
gpu_mtp_code brisk rep0: 30.6 (25s) 77 of 83 guesses accepted
gpu_mtp_code old rep0: 31.248 (17s) accept 57.222%
gpu_mtp_code new rep0: 31.14 (7s) accept 56.667%
gpu_mtp_code old rep1: 31.614 (7s) accept 57.222%
gpu_mtp_code new rep1: 31.293 (7s) accept 56.667%
gpu_mtp_code brisk rep1: 31.0 (11s) 77 of 83 guesses accepted
gpu_mtp_code new rep2: 30.916 (17s) accept 56.667%
gpu_mtp_code brisk rep2: 31.0 (11s) 77 of 83 guesses accepted
gpu_mtp_code old rep2: 31.2 (18s) accept 57.222%
SUMMARY gpu_mtp_code brisk: median 31.0 runs [30.6, 31.0, 31.0] 77 of 83 guesses accepted
SUMMARY gpu_mtp_code old: median 31.248 runs [31.248, 31.614, 31.2] accept 57.222%
SUMMARY gpu_mtp_code new: median 31.14 runs [31.14, 31.293, 30.916] accept 56.667%
gpu_mtp_once brisk rep0: 27.1 (10s) 52 of 75 guesses accepted
gpu_mtp_once old rep0: 22.089 (18s) accept 31.034%
gpu_mtp_once new rep0: 22.183 (7s) accept 31.034%
gpu_mtp_once old rep1: 22.263 (7s) accept 31.034%
gpu_mtp_once new rep1: 22.256 (7s) accept 31.034%
gpu_mtp_once brisk rep1: 27.2 (10s) 52 of 75 guesses accepted
gpu_mtp_once new rep2: 22.003 (18s) accept 31.034%
gpu_mtp_once brisk rep2: 27.2 (10s) 52 of 75 guesses accepted
gpu_mtp_once old rep2: 22.027 (18s) accept 31.034%
SUMMARY gpu_mtp_once brisk: median 27.2 runs [27.1, 27.2, 27.2] 52 of 75 guesses accepted
SUMMARY gpu_mtp_once old: median 22.089 runs [22.089, 22.263, 22.027] accept 31.034%
SUMMARY gpu_mtp_once new: median 22.183 runs [22.183, 22.256, 22.003] accept 31.034%
```
