# Qwen4-35B-A3B Q4_K_M, GPU, MacBook Air M4 (2026-12-05), brisk c50f1d3, llama.cpp 230c2d5d

Medians of 3 runs (brisk), means of 3 (llama-bench), 20-45 s cool-downs, under caffeinate -dims.

```
brisk GPU pp497: 296.5 (runs: 296.3 297.1 296.5)
brisk GPU tg128: 20.8 (runs: 20.8 21.2 20.8)
brisk GPU+head tg128 (Once): 23.4 (runs: 23.3 23.4 23.4)
brisk GPU code answer 160: 20.8 (runs: 20.8 20.8 21.1)
brisk GPU+head code answer 160: 27.0 (runs: 27.0 27.0 27.0)
brisk GPU pp4872: 231.3 (runs: 233.2 231.3 226.1)
brisk GPU tg64 after 4872: 17.4 (runs: 17.6 17.4 17.3)
--- llama.cpp
| qwen4exp 35B.A3B Q4_K - Medium |  30.63 GiB |    55.52 B | MTL,BLAS   |       4 |           pp512 |        300.13 ± 7.20 |
| qwen4exp 35B.A3B Q4_K - Medium |  30.63 GiB |    55.52 B | MTL,BLAS   |       4 |           tg128 |         23.41 ± 0.05 |
| qwen4exp 35B.A3B Q4_K - Medium |  30.63 GiB |    55.52 B | MTL,BLAS   |       4 |          pp4096 |       205.09 ± 25.35 |
| qwen4exp 35B.A3B Q4_K - Medium |  30.63 GiB |    55.52 B | MTL,BLAS   |       4 |    tg64 @ d4096 |         20.09 ± 0.21 |
0.10.947.531 I decoded  163 tokens in    5.602 seconds, speed:   29.099 t/s
0.10.947.532 I n_accept  = 103
0.10.947.532 I accept    = 57.222%
0.08.691.897 I decoded  163 tokens in    5.407 seconds, speed:   30.145 t/s
0.08.691.900 I n_accept  = 103
0.08.691.900 I accept    = 57.222%
0.07.702.276 I decoded  163 tokens in    5.516 seconds, speed:   29.551 t/s
0.07.702.279 I n_accept  = 103
0.07.702.279 I accept    = 57.222%
```
