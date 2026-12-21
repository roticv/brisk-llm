# Muse Glimmer 1.5: Q4G against Q4_K (2026-12-21)

MacBook Air M4 (10-core GPU, 32 GB), caffeinate -dims. One build; Q4_K runs set BRISK_NO_Q4G=1. `generate models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --gpu --chat -n 300 --no-stop -p "Write a Python function that checks whether a string is a palindrome, then rewrite it to ignore case and spaces."`, plain with `--draft none`, else the DFlash-2 drafter beside the model. Alternating, 60 s pauses. Columns: mode, g = Q4G / k = Q4_K, run, generation tokens/s, prompt.

```
plain g 1 6.7 prompt 174 tokens, 48.8
plain k 1 6.3 prompt 174 tokens, 48.7
plain g 2 6.6 prompt 174 tokens, 48.9
plain k 2 6.2 prompt 174 tokens, 48.2
plain g 3 6.7 prompt 174 tokens, 48.7
plain k 3 6.0 prompt 174 tokens, 46.6
plain text same
draft g 1 15.6 prompt 174 tokens, 38.9
draft k 1 13.8 prompt 174 tokens, 43.8
draft g 2 15.7 prompt 174 tokens, 38.7
draft k 2 14.5 prompt 174 tokens, 39.7
draft g 3 15.6 prompt 174 tokens, 41.9
draft k 3 14.5 prompt 174 tokens, 40.0
draft text same
```
