# Qwen4-35B-A3B Q4_K_M, MacBook Air M4 GPU: generation at agent depths (2026-12-17/18)

Harness: bench.py (as 2026-12-16), engines alternating, caffeinate -dims. Depth texts: brisk sources cut to 16,383 and 24,576 tokens (Qwen4's tokenizer); brisk generate -f <text> -n 64 --no-stop --draft none; llama.cpp e31e6819 llama-completion -f <same text> -n 64 -c 25000 --ignore-eos --temp 0 --no-warmup ("real"), llama-bench -d ("bench", random tokens). 'before' is brisk e42acdf; 'after' adds the listed sparse attention. Paths shortened.

## First run (20 s pauses): the Air throttled, numbers unusable

```

=== 2026-12-17 21:27:09 reps=1 items=['gpu_d16384'] engines=[('brisk', 'brisk', 'depth/brisk'), ('llama', 'bench', 'llama-new/build/bin'), ('real', 'real', 'llama-new/build/bin')]
gpu_d16384 brisk rep0: 18.7 (100s) 
gpu_d16384 bench rep0: 15.667046 (108s) 
gpu_d16384 real rep0: 19.07 (121s) 
SUMMARY gpu_d16384 brisk: median 18.7 runs [18.7] 
SUMMARY gpu_d16384 bench: median 15.667046 runs [15.667046] 
SUMMARY gpu_d16384 real: median 19.07 runs [19.07] 

=== 2026-12-17 21:32:49 reps=3 items=['gpu_tg', 'gpu_d16384', 'gpu_d24576'] engines=[('brisk', 'brisk', 'depth/brisk'), ('llama', 'bench', 'llama-new/build/bin'), ('real', 'real', 'llama-new/build/bin')]
gpu_tg brisk rep0: 18.8 (14s) 
gpu_tg bench rep0: 19.24189 (17s) 
gpu_tg bench rep1: 23.538247 (8s) 
gpu_tg brisk rep1: 24.0 (13s) 
gpu_tg brisk rep2: 24.1 (22s) 
gpu_tg bench rep2: 24.260722 (15s) 
SUMMARY gpu_tg brisk: median 24.0 runs [18.8, 24.0, 24.1] 
SUMMARY gpu_tg bench: median 23.538247 runs [19.24189, 23.538247, 24.260722] 
gpu_d16384 brisk rep0: 17.9 (91s) 
gpu_d16384 bench rep0: 19.151182 (96s) 
gpu_d16384 real rep0: 15.18 (87s) 
gpu_d16384 bench rep1: 15.20887 (93s) 
gpu_d16384 real rep1: 15.19 (99s) 
gpu_d16384 brisk rep1: 16.5 (118s) 
gpu_d16384 real rep2: 15.03 (106s) 
gpu_d16384 brisk rep2: 18.3 (120s) 
gpu_d16384 bench rep2: 17.807777 (92s) 
SUMMARY gpu_d16384 brisk: median 17.9 runs [17.9, 16.5, 18.3] 
SUMMARY gpu_d16384 bench: median 17.807777 runs [19.151182, 15.20887, 17.807777] 
SUMMARY gpu_d16384 real: median 15.18 runs [15.18, 15.19, 15.03] 
gpu_d24576 brisk rep0: 14.2 (183s) 
gpu_d24576 bench rep0: 16.303433 (146s) 
gpu_d24576 real rep0: 18.78 (136s) 
gpu_d24576 bench rep1: 17.279239 (131s) 
gpu_d24576 real rep1: 18.48 (131s) 
gpu_d24576 brisk rep1: 13.6 (198s) 
gpu_d24576 real rep2: 17.13 (161s) 
gpu_d24576 brisk rep2: 15.2 (190s) 
gpu_d24576 bench rep2: 16.166132 (155s) 
SUMMARY gpu_d24576 brisk: median 14.2 runs [14.2, 13.6, 15.2] 
SUMMARY gpu_d24576 bench: median 16.303433 runs [16.303433, 17.279239, 16.166132] 
SUMMARY gpu_d24576 real: median 18.48 runs [18.78, 18.48, 17.13] 
```

## 24k with 120 s cool-downs, before, then after (24k and 16k)

```

=== 2026-12-17 22:21:32 reps=5 items=['gpu_d24576'] engines=[('brisk', 'brisk', 'depth/brisk'), ('real', 'real', 'llama-new/build/bin')]
gpu_d24576 brisk rep0: 16.1 (157s)
gpu_d24576 real rep0: 22.12 (116s)
gpu_d24576 real rep1: 22.07 (105s)
gpu_d24576 brisk rep1: 18.1 (146s)
gpu_d24576 brisk rep2: 18.3 (143s)
gpu_d24576 real rep2: 22.71 (113s)
gpu_d24576 real rep3: 22.76 (104s)
gpu_d24576 brisk rep3: 19.0 (136s)
gpu_d24576 brisk rep4: 18.7 (150s)
gpu_d24576 real rep4: 22.74 (113s)
SUMMARY gpu_d24576 brisk: median 18.3 runs [16.1, 18.1, 18.3, 19.0, 18.7]
SUMMARY gpu_d24576 real: median 22.71 runs [22.12, 22.07, 22.71, 22.76, 22.74]

=== 2026-12-18 09:30:03 reps=4 items=['gpu_d24576', 'gpu_d16384'] engines=[('brisk', 'brisk', 'depth/brisk-new'), ('real', 'real', 'llama-new/build/bin')]
gpu_d24576 brisk rep0: 22.6 (135s)
gpu_d24576 real rep0: 22.84 (113s)
gpu_d24576 real rep1: 22.87 (103s)
gpu_d24576 brisk rep1: 22.5 (139s)
gpu_d24576 brisk rep2: 22.6 (145s)
gpu_d24576 real rep2: 22.8 (112s)
gpu_d24576 real rep3: 22.78 (104s)
gpu_d24576 brisk rep3: 22.6 (132s)
SUMMARY gpu_d24576 brisk: median 22.6 runs [22.6, 22.5, 22.6, 22.6]
SUMMARY gpu_d24576 real: median 22.82 runs [22.84, 22.87, 22.8, 22.78]
gpu_d16384 brisk rep0: 22.9 (93s)
gpu_d16384 real rep0: 23.56 (79s)
gpu_d16384 real rep1: 23.48 (68s)
gpu_d16384 brisk rep1: 23.0 (82s)
gpu_d16384 brisk rep2: 22.9 (84s)
gpu_d16384 real rep2: 23.6 (77s)
gpu_d16384 real rep3: 23.58 (67s)
gpu_d16384 brisk rep3: 22.8 (83s)
SUMMARY gpu_d16384 brisk: median 22.9 runs [22.9, 23.0, 22.9, 22.8]
SUMMARY gpu_d16384 real: median 23.57 runs [23.56, 23.48, 23.6, 23.58]
```
