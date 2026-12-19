Muse Glimmer 1.5 (INT4 Q4_K), `--effort high` (the `glimmer-high` preset), its DFlash-2 drafter, seed 1, the publisher's sampling (temperature 1, top-k 64, top-p 0.95), 5400 s a run. On `cache-bugs` the memory check left the drafter out (19.87 GB needed, 18.90 GB free at its start).

| model | passed | steps (mean) | generated tokens (mean) | context used (mean) | tool calls (mean) | wall s (mean) | gen tok/s | guesses accepted |
|---|---|---|---|---|---|---|---|---|
| glimmer-high | 5/5 | 14.8 | 11183 | 16677 | 13.8 | 2298 | 5.2 | 36191/92981 |

| model | task | passed | end | steps | generated | context | tool calls (failed) | wall s |
|---|---|---|---|---|---|---|---|---|
| glimmer-high | cache-bugs | yes | done | 15 | 6517 | 13813 | 14 (0) | 1754.6 |
| glimmer-high | calc-spec | yes | done | 10 | 12901 | 15968 | 9 (0) | 2376.0 |
| glimmer-high | rust-intervals | yes | done | 17 | 10655 | 18506 | 16 (0) | 1759.8 |
| glimmer-high | crash-trace | yes | done | 18 | 5053 | 10916 | 17 (0) | 881.5 |
| glimmer-high | close-pairs | yes | done | 14 | 20788 | 24182 | 13 (0) | 4717.5 |
