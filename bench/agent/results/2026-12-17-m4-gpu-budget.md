| model | passed | steps (mean) | generated tokens (mean) | context used (mean) | tool calls (mean) | wall s (mean) | gen tok/s | guesses accepted |
|---|---|---|---|---|---|---|---|---|
| qwen4-draft | 2/2 | 11.0 | 10532 | 13644 | 11.5 | 623 | 18.5 | 9270/11800 |
| inkling | 1/2 | 11.0 | 22280 | 25467 | 10.0 | 1784 | 13.0 | - |

| model | task | passed | end | steps | generated | context | tool calls (failed) | wall s |
|---|---|---|---|---|---|---|---|---|
| qwen4-draft | calc-spec | yes | done | 11 | 8993 | 12019 | 11 (0) | 526.1 |
| qwen4-draft | close-pairs | yes | done | 11 | 12071 | 15269 | 12 (0) | 720.7 |
| inkling | calc-spec | no | timeout | None | None | None | None (None) | 1800.0 |
| inkling | close-pairs | yes | done | 11 | 22280 | 25467 | 10 (0) | 1767.3 |
