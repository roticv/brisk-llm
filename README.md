# brisk-llm

A small LLM inference engine in Rust (and Metal shaders), built for two machines: a MacBook Air M4 (CPU and Metal GPU) and a Raspberry Pi 4. It runs Qwen3, Qwen3.5, Qwen4 (the 35B-A3B MoE), Inkling 2 Mini (a looped MoE), Muse Glimmer 1.5 (a dense 30B), Qwen2.5, Llama 3.x, Gemma 3, Gemma 4 (with the 26B-A4B MoE), Phi-4-mini, LFM2, SmolLM3 and BitNet b1.58 models from GGUF files and aims to match or beat llama.cpp on them. `ROADMAP.md` has the plan and where it stands; `bench/RESULTS.md` has the measurements.

## What it does

- Reads GGUF files directly (bounds-checked parser, fuzzed), using quantised weights in place from the memory map; a model split into shards (`name-00001-of-00003.gguf`) loads from its first shard.
- Weight formats: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, NVFP4 and the ternary TQ2_0. At load, matrices are repacked into the layout the machine's kernels want: four-row interleaved on CPUs with `i8mm`, and for ternary weights on CPUs without it a 16-row lookup-table layout (bitnet.cpp's method: per-token tables of pair sums read with `tbl`, no multiplier).
- NEON kernels in three variants (baseline for the Cortex-A72, `dotprod`, `i8mm`/`smmla`), chosen at startup; batched prompt processing with banded, multi-token kernels for every format; a half-precision K/V cache; a thread pool that hands out work dynamically so efficiency cores help.
- Metal backend (`--gpu`) for all of the above formats on Apple silicon: weights used in place from the memory map, K/V cache on the GPU, simdgroup-matrix kernels for prompts, one command buffer per batch; shaders compiled at startup, so no Metal toolchain is needed.
- `brisk agent`: a coding agent in the process: the model reads, edits and tests code in a project directory with tools, the session's cache kept across steps so each evaluates only the new tokens (see The agent below).
- Image input for Qwen3.5, Qwen4, Gemma 4 (E2B, E4B, 12B), Inkling 2 and Muse Glimmer 1.5 with llama.cpp's vision projector files (`--mmproj`), and audio input (WAV) for Gemma 4 with the same files, encoded on the CPU or the GPU and checked against llama.cpp's libmtmd (see Images and Audio below).
- An OpenAI-compatible server (`brisk serve`), a memory preflight that refuses a model that would swap (a drafter named with `--draft` counted with it), and `brisk pull` for the verified model files.
- Models: Qwen3 (0.6B, 1.7B), Qwen2.5 (1.5B) and the DeepSeek-R1-Distill-Qwen 1.5B, Llama 3.2 (1B, 3B), Mistral 7B v0.3, SmolLM2 1.7B, Gemma 3 (1B, stock Q4_K_M and pure Q4_0 files), Gemma 4 (E2B, E4B, 12B, the 26B-A4B MoE), Phi-4-mini, LFM2 (1.2B), SmolLM3 3B, Qwen3.5 0.8B, Qwen4-35B-A3B (mixture of experts, hyper-connections, sparse attention and an n-gram embedding), Inkling 2 Mini (ggml-org's NVFP4 file: a 24-layer MoE whose layers 6-17 run three times per token, with attention residuals over depth, relative-position bias, short convolutions and loop controllers), Muse Glimmer 1.5 30B (Meta's INT4-Q4_K file: 52 dense layers, three sliding-window layers to each global one without RoPE, a gated attention output, sandwich norms and a soft-capped output) and BitNet b1.58 2B4T — each checked against llama.cpp (tokenizer identical on the test corpus, perplexity, chat template) and pinned. Tokenizers: the Qwen, Llama 3, GPT-2/SmolLM and GPT-4o byte-level BPEs, the Llama/Mistral and Gemma 3 SentencePiece ones, Gemma 4's character BPE. `--chat` and the server apply each file's turn format.
- Greedy and temperature/top-k/top-p sampling; speculative decoding with lookup (n-gram) or model drafting, with Muse Glimmer's DFlash-2 drafter on the GPU (a 5-layer model that guesses 7 tokens in one pass from the target's hidden states: about 2.5x on the M4, 15.6 tokens/s against llama.cpp's 12.8 and Meta's own engine's 15.4, the weights repacked at load into 7% fewer bytes, taken by default when its `dflash-*.gguf` lies beside the model; see `bench/RESULTS.md`), or with Qwen4's own multi-token prediction head (taken by default in `generate`, `agent` and `serve` when its `mtp-*.gguf` lies beside the model, as `brisk pull` puts it, and fits in memory, with or without images — a line on stderr says so, `--draft none` turns it off — or named with `--draft`), greedy or sampled: sampled output keeps exactly the distribution of plain sampling (speculative sampling: a guess is taken with the probability the sampler's distribution, after temperature, top-k and top-p, gives it, otherwise a token is drawn from the rest), and greedy output is exactly greedy decoding's where a verification batch rounds as single tokens do (checked on Qwen4: the GPU's small batches, and on the CPU up to 3 tokens; the CPU's i8mm tiles for 4 or more round differently).

## Build

Needs Rust 1.85+ (from [rustup](https://rustup.rs), or Debian 13's packaged `rustc`; CI builds with 1.85 to keep that true); cargo is the only build. The program is Rust: the command line, the GGUF parser, model loading, downloads, tokenizer, chat templates and HTTP server in `rust/`, the CPU engine (forward passes, threads, sampling, speculative decoding) in `rust/engine`, the quantised formats and CPU kernels in `rust/kernels`, and the Metal backend's host side (pipelines, buffers, the encoding of each forward pass) in `rust/metal`, with the shaders in `src/metal/kernels.metal` (embedded in the binary).

```
cd rust && cargo build --release      # makes rust/target/release/brisk
```

`cargo build` (no `--release`) makes a debug build, `rust/target/debug/brisk`, with overflow checks and debug assertions everywhere (the release build keeps overflow checks only in the `brisk` crate, which reads the untrusted input). `--no-default-features` leaves out the Metal backend on macOS. A static Linux binary, the C runtime linked in (as the release binary is): `RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target aarch64-unknown-linux-gnu`, which makes `rust/target/aarch64-unknown-linux-gnu/release/brisk`.

## Run

```
rust/target/release/brisk pull                      # lists the verified model files
rust/target/release/brisk pull qwen3-1.7b lfm2-1.2b # downloads them into models/ (resumable; needs curl)
rust/target/release/brisk info models/Qwen3-1.7B-Q4_0.gguf
rust/target/release/brisk info --memory models/Qwen3-1.7B-Q4_0.gguf 4096   # what a 4096-token session needs, CPU and GPU
rust/target/release/brisk generate models/Qwen3-1.7B-Q4_0.gguf --chat --no-think -p "Name three primary colours."
rust/target/release/brisk generate models/Qwen3-1.7B-Q4_0.gguf -f prompt.txt -n 200 -t 4 --draft lookup
rust/target/release/brisk generate models/Qwen3-1.7B-Q4_0.gguf -f prompt.txt -n 200 --gpu
rust/target/release/brisk perplexity models/Qwen3-1.7B-Q4_0.gguf -f text.txt
rust/target/release/brisk serve models/gemma-4-E2B-it-Q4_0.gguf --gpu --port 8080
```

### On a Raspberry Pi 4

A release binary (static, runs on any 64-bit Arm Linux; `curl` is the only thing it needs, for `pull`):

```
sudo apt install curl
curl -sL https://github.com/roticv/brisk-llm/releases/latest/download/brisk-linux-aarch64.tar.gz | tar xz --strip-components=1
./brisk pull lfm2-1.2b                               # 0.7 GB; or qwen3-0.6b, gemma-3-1b, llama-3.2-1b
./brisk serve models/LFM2-1.2B-Q4_0.gguf --host 0.0.0.0 --ctx 2048
```

Or from source: `sudo apt install cargo gcc` (gcc being the linker cargo calls; Debian 13's Rust is new enough) or [rustup](https://rustup.rs), then `cd rust && cargo build --release` makes `rust/target/release/brisk`; the static build command under Build above makes the release binary. Releases also carry a macOS arm64 build with the Metal backend.

Then point a chat front-end on another machine at `http://raspberrypi.local:8080/v1`. The 1B-2B files answer at 4-10 tokens/s (`bench/RESULTS.md` has every file); a 4 GB Pi holds the 1B-2B files comfortably and Gemma 4 E2B with `--ctx 1024`. Before loading, `generate`, `perplexity` and `serve` estimate what the session needs against the memory and refuse with the breakdown and a fix (`--ctx`, a smaller file) when it would not fit even with other programs' memory compressed or swapped out, and warn when it fits only that way, since a model that does not fit swaps rather than fails and a Pi swapping to its SD card is unusable (`BRISK_NO_MEMORY_CHECK=1` skips the check). On macOS the free memory is counted as Activity Monitor does: all but the wired memory, the compressor and other programs' own memory (`brisk info --memory` shows both figures). The server pages the weights in and runs a warm-up token before it listens, so the first request does not wait for the SD card.

### The server

`brisk serve` is an OpenAI-compatible API over one model: `POST /v1/chat/completions` (streamed or not), `/v1/completions`, `/v1/models`, `/health`. Point a chat front-end (Open WebUI, LibreChat, an editor plugin) or the OpenAI SDKs at `http://127.0.0.1:8080/v1` with any API key. Each file's chat template is applied (rendered byte for byte as llama.cpp's Jinja engine renders it, checked in `tests/compare_chat.py` for plain, thinking and tool requests on every model); `tools` are rendered for Qwen, Llama 3, Gemma 4, Inkling and Muse Glimmer files (a 400 for templates without a tool format) and the model's calls come back as `tool_calls` with `finish_reason: "tool_calls"`, streamed as one delta at the end; `tool` messages and assistant `tool_calls` render for the next round; a `<think>` block (Qwen3, DeepSeek-R1) is returned as `reasoning_content` on the message and in the streamed deltas, with `content` holding only the answer, as llama-server and the DeepSeek API do (`"reasoning_format": "inline"` keeps it in `content`); `enable_thinking: false` (top level or in `chat_template_kwargs`) turns Qwen3's reasoning off, and `enable_thinking: true` turns Gemma 4's on (off in its template by default; its thought channel is returned the same way); `temperature`, `top_p`, `top_k`, `seed`, `stop` and `max_tokens` are honoured. The session is kept between requests, so a conversation's next turn evaluates only the new tokens (`-v` logs how many were reused; Qwen3.5, Qwen4 and Inkling, whose recurrent states and sliding-window rings cannot step back far, keep a checkpoint of their state near the end of each of the last four prompts and resume from it); one request runs at a time and the others wait their turn in arrival order — `--queue <n>` (default 8) caps how many may wait, beyond which a request gets a 503 with `Retry-After`, and `/health` reports `busy`, `queued` and `queue_limit`. `--draft` speculates as `generate` does (Qwen4's prediction head, by default when it lies beside the model; Muse Glimmer's DFlash-2 drafter, by default on the GPU; a draft model or `lookup`; `--draft-tokens`; `none`), at the request's sampling, with the same output distribution (greedy: the same text) — Qwen4 with its head answers about 20% faster on the M4's GPU; `-v` logs the guesses accepted. With `--mmproj` too: the head and `lookup` follow images and audio (a draft model, which cannot see them, is refused). `--ctx` sets the context the session holds (default: the model's, capped at 8192), `--host 0.0.0.0` exposes it on the network, `--no-prefetch` skips the page-in at start and `--mlock` pins the weights. SIGINT or SIGTERM stops it cleanly: a streamed answer in flight gets its finish chunk and `[DONE]`, then the process exits.

### The agent

`brisk agent` is a coding agent built in: the model reads, edits and tests the code of a project directory with tools, in the process (no server), as Claude Code does with its model. It is meant for Qwen4-35B-A3B, Inkling 2 Mini, Gemma 4 26B-A4B and Muse Glimmer 1.5 (on the GPU, with its DFlash-2 drafter), and runs any model whose chat template has a tool format (Qwen3/3.5, Gemma 4, Llama 3 too, if less well):

```
cd my-project
brisk agent ../models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --gpu "The test in tests/test_calc.py fails; fix it."
brisk agent ../models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --gpu          # at a terminal: asks for the task
brisk agent ../models/Inkling-2-Mini-NVFP4.gguf --gpu --dir ~/src/thing --allow "python3 -m unittest" -f task.md --log run.jsonl
brisk agent ../models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --gpu --draft none "..."   # without the prediction head
```

- **Tools**: `read_file` (numbered lines, a line range; 400 lines or 20 KB a call), `list_dir` (optionally recursive), `grep` (a regular expression or literal text over the tree, skipping `.git`, `target`, `node_modules`, caches and binary files; brisk's own small matcher), `edit_file` (old text that must occur exactly once, replaced by new text), `write_file`, and `run` (a command through `/bin/sh -c` in the project directory, stdout and stderr together, a timeout of 120 s by default, killed with its process group; long output keeps its head and tail). Every failure comes back to the model as a sentence saying what went wrong and what to do instead (the text occurs 3 times, at lines ...; the path is outside the project; it seems to include read_file's line numbers), and a tool call that does not parse gets a note asking for it again rather than ending the turn as an answer. The file tools name their path `file_path`, which sorts before their other arguments (Gemma 4 writes arguments in that order); `path` and `file` are taken too. Every result is capped at 16 KB, so one `cat` cannot flood the context.
- **Safety**: every path is resolved (symbolic links and `..` included) and must lie inside `--dir` (default: the current directory), new files included. A command runs only after the user approves it at the terminal (yes, no, or always for commands starting with the same two words), unless `--yes` is given or it starts with an `--allow` prefix and does not chain, substitute or redirect (no `;`, `&`, `|`, `<`, `>`, `$`, backquote or parenthesis). Without a terminal and without `--yes`, commands are refused to the model. Commands run sandboxed by default: they read anything you can, but write only in the project, a private `TMPDIR` (removed at exit) and any `--writable <dir>`, and open no network connection unless `--net` is given. On macOS this is `sandbox-exec` with a generated profile; on Linux it is Landlock (Linux 5.13, network blocking from 6.7; TCP only). If the sandbox cannot be set up, the agent stops rather than run commands unconfined; `--sandbox off` runs them as you. Raspberry Pi OS's kernel is built without Landlock, so on the Pi that means `--sandbox off`. The sandbox keeps a command from writing outside the project, but anything it may read it can also put into the project, so `--yes` is still best used in a throwaway copy.
- **The conversation**: the task (an argument or `-f`; at a terminal it may be left out, and the first message is asked for once the model is loaded), then, at a terminal, further messages. A turn ends when the model answers without calling a tool, after `--max-steps` model turns (50) per message, or when the context (`--ctx`, default 32,768 tokens, subject to the memory check) is full: the agent stops with a message. Nothing trims or summarises the conversation yet.
- **At the prompt**: the terminal's own line editing (cooked mode; no readline). A line ending in `\` continues the message on the next; text pasted with several lines is one message (bracketed paste, turned on while the agent runs and off when it exits; press Enter after pasting). `/help` lists the keys, `/exit`, an empty message or Ctrl-D ends the conversation. Lines are limited by the terminal's input buffer (1,024 bytes a line on macOS): paste longer text, or put it in a file and ask the model to read it.
- **Ctrl-C** stops what is going on and comes back to the prompt, keeping the conversation: while the model writes, at the next token (what it wrote is kept, its turn closed as the template closes it, calls it had not finished dropped and finished ones answered "not run"); while a command runs, its process group is killed and the result says it was interrupted; while a prompt is evaluated, between its batches of 512 tokens; at an approval question it means no. The next message starts with a note that the last turn was interrupted. At the prompt, Ctrl-C ends the conversation (the terminal discards a line being typed; a message being continued is dropped first). Two within a second exit at any point (a third, if the program is still busy, leaves at once). Without a terminal, Ctrl-C keeps its default effect.
- **Display**: the answer streams; reasoning is dimmed (or between `<think>` tags when the output is not a terminal); each call is shown in a line with a one-line summary of its result; a last line gives the steps, tokens and speeds (`-v`: a line per step). `--log <file>` writes a JSONL transcript: every message, call, result and timing.
- **The cache across steps**: a step evaluates only what is new: the tool results and the next turn's header, not the conversation. Both templates keep earlier reasoning (Qwen4's `preserve_thinking` defaults to true; Inkling's renders every `reasoning_content`), within a user turn and across them, so appending is exactly what the template renders. After each turn the conversation is rendered (before the turn, up to the turn, and in full) and the session appends the turn's closing and the new messages as the full render has them; when the model wrote its turn as the template would render it (109 of 112 turns in the comparison runs), the session then holds the full render's tokens exactly. A turn written otherwise (a newline the template trims) is kept as the model wrote it and counted (`deviation` in the log), not re-evaluated. A template that rewrites earlier turns (Qwen3 drops reasoning before the last user message) is re-synchronised from the longest common prefix at a new user message. Tool results and user text are tokenized as plain text: a file that contains `<|im_end|>` cannot become a control token. Measured on the M4's GPU (`bench/RESULTS.md`, Agent): a step evaluates a median of 156 tokens in 1.1 s on Qwen4 and 242 tokens in 2.6 s on Inkling, where re-evaluating the conversation would take a median of 11 s and 24 s (and grows with it); a new user message costs its own tokens, about 50. On Qwen3-1.7B a new user message re-evaluated 489 tokens instead of about 30.
- **Sampling**: the model's published settings unless overridden (`--temp`, `--top-k`, `--top-p`, `--seed`): Qwen4 temperature 1.0, top-p 0.95, top-k 20 (its model card's thinking-mode settings and generation_config.json; with `--effort off`, the card's non-thinking 0.7, 0.8, 20, but not its presence penalty of 1.5, which brisk's sampler lacks); Inkling 2 temperature 1.0 with no truncation (its generation_config.json gives only the temperature); Muse Glimmer temperature 1.0, top-p 0.95, top-k 64 (its model card). GGUF files carry these as `general.sampling.*`, which is where they are read from; files without them get 0.7 / 20 / 0.95. Greedy decoding tends to loop in agent use.
- **`--draft`**: Qwen4's prediction head (`mtp-*.gguf`; the default when it lies beside the model and fits), another model, `lookup` or `none`, as for `generate`, with the model's published sampling (or `--temp 0`): a guess is taken with the probability the sampler gives it, so the output's distribution is plain sampling's; for a given seed the text differs from a run without `--draft`.
- **Comparing models**: `bench/agent/run.py` runs the agent on the tasks in `bench/agent/tasks` (Python and Rust fixtures, from a two-line fix to a multi-module crash or a speed-up, each with a task text and hidden tests the agent never sees), checks the result and writes a table; `bench/RESULTS.md` (Agent) has Qwen4 against Inkling, and `bench/agent/results/` the runs.
- **Missing**: trimming or summarising a conversation that fills the context; reading images; parallel tool calls run concurrently (they run in order); a sandbox (commands run as you, confined only by the approval).

### Images

With a vision projector (llama.cpp's `mmproj` GGUF files) brisk reads images: PNG and JPEG, decoded by memory-safe Rust (`png`, `zune-jpeg`), preprocessed and encoded as llama.cpp's libmtmd does it, and fed to the model in place of the image's placeholder tokens, on the CPU and the GPU. The encoders:

| Projector (`mmproj` file) | Model | Encoder |
|---|---|---|
| `qwen3vl_merger` (ggml-org's Qwen3.5, unsloth's Qwen4) | Qwen3.5, Qwen4 | ViT with 2D rotary positions, 2 x 2 merger; image tokens at M-RoPE positions |
| `gemma4v` (ggml-org's `mmproj-gemma-4-E2B-it-Q8_0.gguf`, `...-E4B-...`) | Gemma 4 E2B, E4B | ViT with clamped projections, 3 x 3 pooling; 70-1,120 tokens |
| `gemma4uv` (ggml-org's `mmproj-gemma-4-12B-it-Q8_0.gguf`) | Gemma 4 12B | no transformer: 48 x 48 patches normalised and projected; the model attends among an image's tokens both ways (its sliding-window layers), so an image is one batch of at most 512 tokens, as llama.cpp's default micro-batch caps it |
| `inkling2v` (ggml-org's `mmproj-Inkling-2-Mini-Q8_0.gguf`) | Inkling 2 Mini | ViT with a class token, 2 x 2 merge; the image padded, not resized, up to 4,096 tokens; in chat each image gets a message block of its own |
| `muse-glimmer-1.5` (Meta's `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, 1.7 GB) | Muse Glimmer 1.5 | 50-layer ViT (Q4_1 and Q8_0 weights) attending within 32 x 32-patch windows (all patches on every fourth layer and the last), 2 x 2 merge, a three-layer MLP; the image stretched (Lanczos) to the grid nearest its shape, up to 1,024 tokens (896 x 896 pixels) |

Gemma 4's files also hold its audio encoder (see Audio below).

```
curl -LO --output-dir models https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/main/mmproj-Qwen3.5-0.8B-Q8_0.gguf
rust/target/release/brisk generate models/Qwen3.5-0.8B-Q4_0.gguf --mmproj models/mmproj-Qwen3.5-0.8B-Q8_0.gguf \
    --image tests/images/shapes.png --chat --no-think -p "Describe this image."
rust/target/release/brisk serve models/Qwen3.5-0.8B-Q4_0.gguf --mmproj models/mmproj-Qwen3.5-0.8B-Q8_0.gguf --gpu
rust/target/release/brisk encode models/mmproj-Qwen3.5-0.8B-Q8_0.gguf tests/images/shapes.png   # sizes and encode time
rust/target/release/brisk generate models/gemma-4-E2B-it-Q4_0.gguf --mmproj models/mmproj-gemma-4-E2B-it-Q8_0.gguf \
    --image photo.jpg --chat -p "Describe this image in one sentence." --gpu
```

An image goes where the prompt says `<__media__>`, or before the prompt (`--image` repeats for several). The server takes OpenAI `image_url` content parts with `data:` URLs (base64; remote URLs are not fetched); a conversation's later turns reuse the session's prefix, images compared by their bytes, and the last few encoded images are kept. Images are resized to the encoder's pixel budget (8 to 4,096 merged 32 x 32 patches for Qwen: an image larger than about 2048 x 2048 is scaled down, a 1-megapixel image is about 1,000 tokens; Gemma 4: 70 to 1,120 tokens of 48 x 48 pixels, 512 for the 12B; Inkling: tokens of 40 x 40 pixels at the image's own size, up to 4,096). `--gpu` encodes on the GPU too (`BRISK_CPU_IMAGE_ENCODER=1` keeps the encoder on the CPU). Not yet: video, `--draft` with images or audio.

### Audio

Gemma 4's projector files carry an audio encoder too, and with them brisk hears audio clips, as llama.cpp's libmtmd does:

| Audio encoder (same `mmproj` file) | Model | Encoder |
|---|---|---|
| `gemma4a` (`mmproj-gemma-4-E2B-it-Q8_0.gguf`, `...-E4B-...`) | Gemma 4 E2B, E4B | 128-bin log-mel frames every 10 ms; two stride-2 convolutions; 12 conformer blocks (half-step MLPs, local attention over the last 12 rows with relative positions, a convolution module); one token per 40 ms; clips cut into 30 s segments, each encoded on its own |
| `gemma4ua` (`mmproj-gemma-4-12B-it-Q8_0.gguf`) | Gemma 4 12B | no encoder: each 640-sample frame (40 ms) RMS-normalised and projected |

```
rust/target/release/brisk generate models/gemma-4-E2B-it-Q4_0.gguf --mmproj models/mmproj-gemma-4-E2B-it-Q8_0.gguf \
    --audio tests/audio/fox16k.wav --chat --no-think -p "Transcribe this audio." --gpu
rust/target/release/brisk generate models/gemma-4-E4B-it-Q4_0.gguf --mmproj models/mmproj-gemma-4-E4B-it-Q8_0.gguf \
    --audio talk.wav --image slide.png --chat -p "<__media__><__media__>Does the talk match the slide?"
rust/target/release/brisk encode models/mmproj-gemma-4-E2B-it-Q8_0.gguf tests/audio/fox16k.wav    # tokens and encode time
```

`--audio` repeats and mixes with `--image`: the media take the prompt's `<__media__>` markers in command-line order (or go before the prompt), each clip between `<|audio>` and `<audio|>`. Files are WAV (8, 16, 24 and 32-bit integer, 32 and 64-bit float, plain or extensible, 1 to 8 channels, 1 to 384 kHz), read by a small decoder of brisk's own (`rust/src/audio/decode.rs`: no dependency, no `unsafe`), mixed to mono and resampled to 16 kHz exactly as llama.cpp's miniaudio does it (its linear resampler and low-pass filter: the samples are bit-identical); MP3 and FLAC, which llama.cpp also reads, are refused with a message to convert them. Clips are limited to 10 minutes (15,000 tokens). The server takes OpenAI `input_audio` content parts (`{"data": <base64 or a data: URL>, "format": "wav"}`; the format is read from the bytes, as llama-server does) and audio in `image_url` `data:` URLs; prefix reuse compares clips by their bytes. `--gpu` encodes on the GPU (`BRISK_CPU_AUDIO_ENCODER=1` keeps it on the CPU). A projector whose audio part is broken or of another kind still loads for images; audio then fails with the reason.

### The GPU

`--gpu` runs the model on the Metal GPU (Apple silicon): every weight format brisk reads, so the common Q4_0 and Q4_K_M downloads run, and the BitNet TQ2_0 file. The weights are used in place from the memory-mapped file, the K/V cache (half precision on both backends, as in llama.cpp) lives on the GPU, and each batch of tokens is one command buffer. The shaders are embedded as source and compiled when the program starts, so no Metal toolchain is needed. For Qwen4 and Inkling 2, `--kv q8` (`generate`, `serve`, `agent`) keeps the GPU's K/V cache in llama.cpp's q8_0 instead (blocks of 32 values with a half scale, 34 bytes: about half the memory, as llama.cpp's `-ctk q8_0 -ctv q8_0`); the default, `--kv auto`, stays in half precision unless q8_0 changes whether the session fits (in the free memory where halves would push other programs' memory out, or at all where halves cannot), and then says so; `--kv f16` forces halves (for output that must not depend on the machine's free memory). q8_0 saves memory only: generation is no faster (`bench/RESULTS.md`). `brisk info --memory <model> <context>` shows both. `--warmup` evaluates the prompt once untimed first, as llama-bench does, for comparable numbers.

### Diagnostics

`brisk generate` prints a timing line to stderr. `BRISK_EVAL_CHUNK=1` makes `perplexity` score one token at a time (the generation kernels rather than the batched ones); `BRISK_PROFILE=1` adds a per-phase breakdown on the CPU, `BRISK_GPU_PROFILE=1` per kernel class on the GPU (each class timed in its own command buffer, so small ones read high), `BRISK_GPU_TIME=1` the GPU time of each batch; `BRISK_GPU_LAYERS=<n>` evaluates only the first n layers while `BRISK_GPU_DEBUG=1` prints each intermediate buffer's magnitude and non-finite count and the last token's residual, and `BRISK_CPU_DEBUG=1` prints the same residual after each layer on the CPU, so the two backends can be compared layer by layer. `BRISK_KERNELS=generic|neon|dotprod|i8mm` caps the kernel set in use. Model files go in `models/` (ignored by git); `brisk pull` fetches the ones brisk is checked against (`rust/src/catalog.rs`: a published GGUF per family), and the pure Q4_0 files used in some benchmarks are made with `llama-quantize --pure`.

## Code style

Rust follows `rustfmt` (`rust/rustfmt.toml`); `cargo clippy --workspace --all-targets -- -D warnings` is clean. `.clang-format` holds the Metal shaders' style; every control statement's body is braced. Enable the pre-commit hook once per clone, which formats the staged Metal and Rust files (`brew install clang-format`):

```
git config core.hooksPath tools/git-hooks
```

## Tests

```
(cd rust && cargo test --workspace)               # the unit tests (debug build): parser, kernels against a float reference, pool, tokenizer, drafter, Metal matmul
python3 tests/check_perplexity.py [--gpu]         # perplexity against pinned values, for the model files present
python3 tests/compare_tokenizer.py <model.gguf>   # token ids against llama.cpp
python3 tests/compare_perplexity.py <model.gguf>  # perplexity against llama.cpp
python3 tests/compare_chat.py                     # chat prompts against llama.cpp's Jinja engine, every model present
python3 tests/server_test.py                      # the API end to end on Qwen3-0.6B
python3 tests/malformed_config.py [--gpu]          # hostile model metadata must fail cleanly (the debug build by default)
build/mtmd_ref <model> <mmproj> <image|audio> <prompt.txt> <n> <out>   # llama.cpp's libmtmd: pixels or samples and features, embeddings, logits, greedy ids
tests/audio/make.sh                               # remakes the test clips (macOS: say, afconvert)
```

The scripts run `rust/target/release/brisk` unless given another binary (`malformed_config.py`: `rust/target/debug/brisk`, from `cd rust && cargo build`).

The GitHub Actions workflow (`.github/workflows/ci.yml`) runs the tests, lints and format check on macOS and Linux ARM runners, builds and tests the Rust workspace with Rust 1.85 (the minimum), replays the fuzz corpus, checks the pinned perplexity of a downloaded Qwen3-0.6B file and runs the server test on it. The Metal matmul test (`rust/metal/tests`: every weight format, gemv and tile, against a float reference) and `check_perplexity.py --gpu` run on the macOS runner too. The GPU is checked against the CPU pins with a 2% tolerance: it keeps activations in float where the CPU quantises them to 8 bits, which is invisible on most models (0.1-0.3%) but worth 1.3% on Qwen2.5-1.5B, whose activation outliers the 8-bit path handles worse (there the GPU is also 1.1% below llama.cpp). After an intentional change to the numerics, re-pin with `python3 tests/check_perplexity.py --update` once `compare_perplexity.py` confirms agreement with llama.cpp. The kernel sets (`BRISK_KERNELS`) agree within about 0.5% in perplexity.

The comparison scripts need `build/llama_ref` (and image and audio checks `build/mtmd_ref`, after building llama.cpp's `mtmd` and `llama-mtmd-cli` targets), built by `tests/ref/build.sh` against a llama.cpp checkout in `baselines/llama.cpp`. Perplexity is the authoritative check for quantised models: 8-bit activation rounding makes per-logit comparison chaotic (llama.cpp's own kernel variants disagree by up to 2 in a logit), while perplexity agrees within about 1% and float32 matches to four decimals.

## Benchmarks

```
bench/run_brisk_bench.sh     # brisk: ~500-token prompt, 128 generated tokens, medians of 5
bench/run_llama_bench.sh     # llama-bench with the same settings
(cd rust && cargo run --release -p brisk-kernels --example membw)              # memory read bandwidth, the ceiling for generation: [max_threads] [mb_per_thread]
(cd rust && cargo run --release -p brisk-kernels --example membw_variants)     # access patterns for streaming reads (AArch64): [mb]
(cd rust && cargo run --release -p brisk-kernels --example kernel_bench)       # the Q4_0 kernels in isolation, one thread: [rows] [cols]
(cd rust && cargo run --release -p brisk-kernels --example kquant_bench)       # the K-quant batched kernels per core: [rows] [cols]
(cd rust && cargo run --release -p brisk-kernels --example attention_bench)    # the attention kernels at prompt shapes: [positions]
(cd rust && cargo run --release -p brisk-kernels --example ternary_lut_bench)  # the ternary kernels: vmull chain against the lookup table (AArch64)
(cd rust && cargo run --release -p brisk-metal --example metal_bench)  # the Metal Q4_0 kernels: GFLOPS and weight bandwidth per shape
(cd rust && cargo run --release -p brisk-metal --example gemv_bench)   # the GPU gemv with cold weights, on Qwen4's shapes
bench/run_mac_sweep.sh       # every file, both backends, against llama-bench, as one table
python3 bench/agent/run.py --models qwen4,inkling --work <dir>   # brisk agent on the coding tasks, checked by hidden tests
```

Benchmarks on the Air are only meaningful with nothing else running; the fanless chassis throttles under sustained compute, so medians of several runs are reported.

## Status

Phases 0-6 of the roadmap are done on both machines (the CPU engine, the Metal backend, the model families), Phase 7's chosen families (Phi-4-mini, LFM2, SmolLM3, Qwen3.5, Qwen4-35B-A3B and Inkling 2 Mini), Phase 8 (the server), most of Phase 9 (the Pi: memory preflight, half-precision cache, prefetch, `pull`, the lookup-table ternary kernel) and Phase 10, the port from C++ to Rust (the whole program, CPU and Metal, with every output bit-identical to the C++ it replaced on the Mac). Open: the tuning items the roadmap lists (a batched GPU gemv for speculative decoding, SME2 kernels, tuning the Pi build for the Cortex-A72).

Against llama.cpp on the same files (`bench/RESULTS.md`, Summary):

- **Raspberry Pi 4:** prompt processing 1.2-1.7x llama.cpp on every file (Q4_0 files 1.6x, K-quant files 1.2-1.5x, BitNet 1.08x); generation level, within 2% on every file, both engines at the memory-bandwidth ceiling (measured unthrottled, with a heat sink, on 2026-11-04; the Rust kernels have since made brisk's Pi prompts another 5-16% faster than that build).
- **M4 CPU (4 threads):** level on generation everywhere (bandwidth-bound); prompts 10-30% ahead on the K-quant files, level on Llama and Phi, 6-12% behind on the Q4_0 and LFM2 files. With all ten cores brisk's generation is 40% ahead because the pool uses the efficiency cores.
- **M4 GPU:** generation within a few percent either way (ahead on the K-quant files and BitNet, 10% behind on Qwen3-0.6B); prompts 3-9% behind on the small models, level on the rest. Inkling 2 Mini: prompts 10% ahead, generation 12% ahead and 1.9x at a depth of 4,096. The batched matmul runs at 85-90% of the GPU's measured matrix peak.

## License

MIT (`LICENSE`).
