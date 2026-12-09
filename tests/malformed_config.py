#!/usr/bin/env python3
"""Hostile model metadata end to end: every case must fail cleanly.

Usage: python3 tests/malformed_config.py [--gpu] [--only=<substring>] [brisk-binary]

Copies small real models (from models/) into a temporary directory with
selected metadata values rewritten to hostile ones (zero, one, odd,
non-dividing, huge, NaN, the wrong type, per-layer arrays too short, ...) and
runs `brisk generate <copy> -p hi -n 1` on each. A case passes when brisk exits
with an error of its own (exit status 1, "error: ..." on stderr) within the
time limit, and stderr holds no panic or sanitizer report. Run it with the
debug build (rust/target/debug/brisk, the default: `cd rust && cargo build`;
it has overflow checks and debug assertions everywhere, the kernels and the
engine included, where the release build turns them off) for the CPU, and
with a release build (rust/target/release/brisk) and --gpu for Metal.
BRISK_NO_MEMORY_CHECK is set, so the memory check cannot mask what
validation should catch. Models that are not present are skipped.
"""

import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
TIMEOUT = 600  # seconds per run (the debug build is slow to load a model)
# A panic (an overflow check or debug assertion; brisk reports it as an
# "internal error") means validation missed the case, as a sanitizer report did.
SANITIZER_MARKS = ("Rust panic", "AddressSanitizer", "UndefinedBehaviorSanitizer", "runtime error:", "LeakSanitizer",
                   "SUMMARY:")

# GGUF value types.
U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
WIDTH = {U8: 1, I8: 1, U16: 2, I16: 2, U32: 4, I32: 4, F32: 4, BOOL: 1, U64: 8, I64: 8, F64: 8}
PACK = {U8: "B", I8: "b", U16: "H", I16: "h", U32: "I", I32: "i", F32: "f", BOOL: "?", U64: "Q", I64: "q", F64: "d"}


class Gguf:
    """A GGUF file's header split into raw metadata entries, its tensor index and where its data starts."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            head = f.read(24)
            magic, self.version, self.n_tensors, n_kv = struct.unpack("<4sIQQ", head)
            assert magic == b"GGUF", path
            # The header is small next to the tensors; read generously and grow if needed.
            size = 1 << 24
            while True:
                f.seek(0)
                buf = f.read(size)
                try:
                    self._parse(buf, n_kv)
                    break
                except (struct.error, IndexError):
                    if len(buf) < size:
                        raise
                    size *= 4

    def _parse(self, buf, n_kv):
        pos = 24
        self.entries = []  # [key, raw bytes of type and value]

        def string(p):
            (n,) = struct.unpack_from("<Q", buf, p)
            if p + 8 + n > len(buf):
                raise IndexError
            return buf[p + 8 : p + 8 + n], p + 8 + n

        def skip(t, p):
            if t == STRING:
                return string(p)[1]
            if t == ARRAY:
                et, count = struct.unpack_from("<IQ", buf, p)
                p += 12
                if et in WIDTH:
                    return p + WIDTH[et] * count
                for _ in range(count):
                    p = skip(et, p)
                return p
            return p + WIDTH[t]

        for _ in range(n_kv):
            key, pos = string(pos)
            (t,) = struct.unpack_from("<I", buf, pos)
            end = skip(t, pos + 4)
            if end > len(buf):
                raise IndexError
            self.entries.append([key.decode(), buf[pos:end]])
            pos = end
        index_start = pos
        for _ in range(self.n_tensors):
            _, pos = string(pos)
            (n_dims,) = struct.unpack_from("<I", buf, pos)
            pos += 4 + 8 * n_dims + 4 + 8
            if pos > len(buf):
                raise IndexError
        self.tensor_index = buf[index_start:pos]
        alignment = 32
        for key, raw in self.entries:
            if key == "general.alignment":
                alignment = struct.unpack_from("<I", raw, 4)[0]
        self.alignment = alignment
        self.data_start = (pos + alignment - 1) // alignment * alignment

    def get(self, key):
        for k, raw in self.entries:
            if k == key:
                return raw
        return None

    def set_raw(self, key, raw):
        for e in self.entries:
            if e[0] == key:
                e[1] = raw
                return
        self.entries.append([key, raw])

    def delete(self, key):
        self.entries = [e for e in self.entries if e[0] != key]

    def write(self, out_path):
        def string(s):
            b = s.encode()
            return struct.pack("<Q", len(b)) + b

        header = struct.pack("<4sIQQ", b"GGUF", self.version, self.n_tensors, len(self.entries))
        header += b"".join(string(k) + raw for k, raw in self.entries) + self.tensor_index
        header += b"\0" * (-len(header) % self.alignment)
        if len(header) == self.data_start and sys.platform == "darwin":
            # The data does not move: a copy-on-write clone (APFS) with the header rewritten
            # in place takes no time or space, which a 17 GB model needs.
            if subprocess.run(["cp", "-c", str(self.path), str(out_path)], capture_output=True).returncode == 0:
                with open(out_path, "r+b") as dst:
                    dst.write(header)
                return
        with open(self.path, "rb") as src, open(out_path, "wb") as dst:
            dst.write(header)
            src.seek(self.data_start)
            shutil.copyfileobj(src, dst, 1 << 24)


def scalar(t, v):
    return struct.pack("<I", t) + struct.pack("<" + PACK[t], v)


def array(t, values):
    return struct.pack("<IIQ", ARRAY, t, len(values)) + b"".join(struct.pack("<" + PACK[t], v) for v in values)


def array_values(raw):
    """(element type, values) of a fixed-width array entry."""
    _, t, count = struct.unpack_from("<IIQ", raw)
    return t, list(struct.unpack_from("<%d%s" % (count, PACK[t]), raw, 16))


def u32(v):
    return ("set", scalar(U32, v))


def f32(v):
    return ("set", scalar(F32, v))


def i32(v):
    return ("set", scalar(I32, v))


def string_value(s):
    b = s.encode()
    return ("set", struct.pack("<IQ", STRING, len(b)) + b)


def resize(n):
    """The array cut (or extended, repeating its last element) to n entries."""
    return ("resize", n)


def element(i, v):
    return ("element", i, v)


def arr(t, values):
    return ("set", array(t, values))


DELETE = ("delete",)


def apply(g, key, edit):
    if edit[0] == "set":
        g.set_raw(key, edit[1])
    elif edit[0] == "delete":
        g.delete(key)
    elif edit[0] == "resize":
        t, values = array_values(g.get(key))
        n = edit[1]
        values = values[:n] + [values[-1]] * max(0, n - len(values))
        g.set_raw(key, array(t, values))
    elif edit[0] == "element":
        t, values = array_values(g.get(key))
        values[edit[1]] = edit[2]
        g.set_raw(key, array(t, values))


NAN = float("nan")
INF = float("inf")

# (model file, case name, [(key, edit), ...])
QWEN3 = "Qwen3-0.6B-Q4_0.gguf"
QWEN35 = "Qwen3.5-0.8B-Q4_0.gguf"
LFM2 = "LFM2-1.2B-Q4_0.gguf"
GEMMA4 = "gemma-4-E2B-it-Q4_0.gguf"
PHI = "Phi-4-mini-instruct-Q4_K_M.gguf"
# Inkling's cases keep every value's width, so the header keeps its length and
# the 17 GB file is cloned rather than copied (see Gguf.write).
INKLING = "Inkling-2-Mini-NVFP4.gguf"
I2 = "inkling2_loop."

CASES = [
    (QWEN3, "architecture gpt2", [("general.architecture", string_value("gpt2"))]),
    (QWEN3, "architecture missing", [("general.architecture", DELETE)]),
    (QWEN3, "block_count missing", [("qwen3.block_count", DELETE)]),
    (QWEN3, "block_count as i32", [("qwen3.block_count", i32(28))]),
    (QWEN3, "block_count 0", [("qwen3.block_count", u32(0))]),
    (QWEN3, "block_count 29 (no tensors)", [("qwen3.block_count", u32(29))]),
    (QWEN3, "block_count 2^32-1", [("qwen3.block_count", u32(2**32 - 1))]),
    (QWEN3, "embedding_length 0", [("qwen3.embedding_length", u32(0))]),
    (QWEN3, "embedding_length 1", [("qwen3.embedding_length", u32(1))]),
    (QWEN3, "embedding_length 1023 (odd)", [("qwen3.embedding_length", u32(1023))]),
    (QWEN3, "embedding_length 2^31", [("qwen3.embedding_length", u32(2**31))]),
    (QWEN3, "head_count 0", [("qwen3.attention.head_count", u32(0))]),
    (QWEN3, "head_count 12 (non-dividing)", [("qwen3.attention.head_count", u32(12))]),
    (QWEN3, "head_count 2^31", [("qwen3.attention.head_count", u32(2**31))]),
    (QWEN3, "head_count 256 (32 per kv head)", [("qwen3.attention.head_count", u32(256))]),
    (QWEN3, "head_count_kv 0", [("qwen3.attention.head_count_kv", u32(0))]),
    (QWEN3, "head_count_kv 3", [("qwen3.attention.head_count_kv", u32(3))]),
    (QWEN3, "head_count_kv 1 (tensor mismatch)", [("qwen3.attention.head_count_kv", u32(1))]),
    (QWEN3, "head_count_kv array too short", [("qwen3.attention.head_count_kv", arr(I32, [8] * 27))]),
    (QWEN3, "head_count_kv array of -1", [("qwen3.attention.head_count_kv", arr(I32, [-1] * 28))]),
    (QWEN3, "head_count_kv array of f32", [("qwen3.attention.head_count_kv", arr(F32, [8.0] * 28))]),
    (QWEN3, "key_length 0", [("qwen3.attention.key_length", u32(0))]),
    (QWEN3, "key_length 48", [("qwen3.attention.key_length", u32(48)), ("qwen3.attention.value_length", u32(48))]),
    (QWEN3, "key_length 4096", [("qwen3.attention.key_length", u32(4096)), ("qwen3.attention.value_length", u32(4096))]),
    (QWEN3, "key_length 2^31", [("qwen3.attention.key_length", u32(2**31)), ("qwen3.attention.value_length", u32(2**31))]),
    (QWEN3, "value_length differs", [("qwen3.attention.value_length", u32(64))]),
    (QWEN3, "feed_forward_length 0", [("qwen3.feed_forward_length", u32(0))]),
    (QWEN3, "feed_forward_length 2^32-1", [("qwen3.feed_forward_length", u32(2**32 - 1))]),
    (QWEN3, "context_length 0", [("qwen3.context_length", u32(0))]),
    (QWEN3, "context_length 1", [("qwen3.context_length", u32(1))]),
    (QWEN3, "context_length 2^32-1", [("qwen3.context_length", u32(2**32 - 1))]),
    (QWEN3, "rope.freq_base 0", [("qwen3.rope.freq_base", f32(0.0))]),
    (QWEN3, "rope.freq_base NaN", [("qwen3.rope.freq_base", f32(NAN))]),
    (QWEN3, "rope.freq_base -1", [("qwen3.rope.freq_base", f32(-1.0))]),
    (QWEN3, "rms_epsilon NaN", [("qwen3.attention.layer_norm_rms_epsilon", f32(NAN))]),
    (QWEN3, "rms_epsilon inf", [("qwen3.attention.layer_norm_rms_epsilon", f32(INF))]),
    (QWEN3, "rms_epsilon 0", [("qwen3.attention.layer_norm_rms_epsilon", f32(0.0))]),
    (QWEN3, "rms_epsilon as u32", [("qwen3.attention.layer_norm_rms_epsilon", u32(1))]),
    (QWEN35, "full_attention_interval 0", [("qwen35.full_attention_interval", u32(0))]),
    (QWEN35, "full_attention_interval 2^32-1", [("qwen35.full_attention_interval", u32(2**32 - 1))]),
    (QWEN35, "ssm.state_size 0", [("qwen35.ssm.state_size", u32(0)), ("qwen35.ssm.inner_size", u32(0))]),
    (QWEN35, "ssm.state_size 512", [("qwen35.ssm.state_size", u32(512)), ("qwen35.ssm.inner_size", u32(8192))]),
    (QWEN35, "ssm.time_step_rank 0", [("qwen35.ssm.time_step_rank", u32(0))]),
    (QWEN35, "ssm.time_step_rank 3", [("qwen35.ssm.time_step_rank", u32(3))]),
    (QWEN35, "ssm.conv_kernel 1", [("qwen35.ssm.conv_kernel", u32(1))]),
    (QWEN35, "ssm.conv_kernel 9", [("qwen35.ssm.conv_kernel", u32(9))]),
    (QWEN35, "rope.dimension_count 512", [("qwen35.rope.dimension_count", u32(512))]),
    (QWEN35, "rope.dimension_count 63 (odd)", [("qwen35.rope.dimension_count", u32(63))]),
    (QWEN35, "head_count_kv array too short", [("qwen35.attention.head_count_kv", arr(U32, [0, 0, 0, 2] * 5))]),
    (LFM2, "head_count_kv array too short", [("lfm2.attention.head_count_kv", resize(15))]),
    (LFM2, "head_count_kv array too long", [("lfm2.attention.head_count_kv", resize(17))]),
    (LFM2, "head_count_kv all zero", [("lfm2.attention.head_count_kv", arr(I32, [0] * 16))]),
    (LFM2, "head_count_kv 3 on attention layers", [("lfm2.attention.head_count_kv", arr(I32, [0, 0, 3] * 5 + [3]))]),
    (LFM2, "shortconv.l_cache 1", [("lfm2.shortconv.l_cache", u32(1))]),
    (LFM2, "shortconv.l_cache 9", [("lfm2.shortconv.l_cache", u32(9))]),
    (LFM2, "shortconv.l_cache missing", [("lfm2.shortconv.l_cache", DELETE)]),
    (GEMMA4, "shared_kv_layers 34 (kv_from_start 1)", [("gemma4.attention.shared_kv_layers", u32(34))]),
    (GEMMA4, "shared_kv_layers 35", [("gemma4.attention.shared_kv_layers", u32(35))]),
    (GEMMA4, "shared_kv_layers 2^32-1", [("gemma4.attention.shared_kv_layers", u32(2**32 - 1))]),
    (
        GEMMA4,
        "shared K/V source of the other kind",
        [("gemma4.attention.sliding_window_pattern", element(14, True))],
    ),
    (GEMMA4, "sliding_window_pattern too short", [("gemma4.attention.sliding_window_pattern", resize(34))]),
    (GEMMA4, "sliding_window_pattern as i32", [("gemma4.attention.sliding_window_pattern", arr(I32, [1] * 35))]),
    (GEMMA4, "sliding_window 0 with sliding layers", [("gemma4.attention.sliding_window", u32(0))]),
    (GEMMA4, "key_length_swa 48", [("gemma4.attention.key_length_swa", u32(48))]),
    (GEMMA4, "key_length_swa 1024", [("gemma4.attention.key_length_swa", u32(1024))]),
    (GEMMA4, "feed_forward_length array too short", [("gemma4.feed_forward_length", resize(34))]),
    (GEMMA4, "feed_forward_length with a 0", [("gemma4.feed_forward_length", element(3, 0))]),
    (GEMMA4, "per_layer_input 2^31", [("gemma4.embedding_length_per_layer_input", u32(2**31))]),
    (GEMMA4, "rope.scaling.factor 0", [("gemma4.rope.scaling.factor", f32(0.0))]),
    (GEMMA4, "final_logit_softcapping NaN", [("gemma4.final_logit_softcapping", f32(NAN))]),
    (PHI, "rope.dimension_count 256 (past the head)", [("phi3.rope.dimension_count", u32(256))]),
    (PHI, "rope.dimension_count 0", [("phi3.rope.dimension_count", u32(0))]),
    (PHI, "rope.scaling.attn_factor NaN", [("phi3.rope.scaling.attn_factor", f32(NAN))]),
    (INKLING, "relative_length 0", [(I2 + "attention.relative_length", u32(0))]),
    (INKLING, "relative_length 2^31", [(I2 + "attention.relative_length", u32(2**31))]),
    (INKLING, "relative_extent 0", [(I2 + "attention.relative_extent", u32(0))]),
    (INKLING, "relative_extent 2^32-1", [(I2 + "attention.relative_extent", u32(2**32 - 1))]),
    (INKLING, "sliding_window 2^32-1", [(I2 + "attention.sliding_window", u32(2**32 - 1))]),
    (INKLING, "shortconv.l_cache 1", [(I2 + "shortconv.l_cache", u32(1))]),
    (INKLING, "shortconv.l_cache 65", [(I2 + "shortconv.l_cache", u32(65))]),
    (INKLING, "attn_res.block_size 0", [(I2 + "attn_res.block_size", u32(0))]),
    (INKLING, "attn_res.block_size 5 (loop core misaligned)", [(I2 + "attn_res.block_size", u32(5))]),
    (INKLING, "log_scale_floor 0", [(I2 + "attention.log_scale_floor", u32(0))]),
    (INKLING, "log_scale_alpha -1", [(I2 + "attention.log_scale_alpha", f32(-1.0))]),
    (INKLING, "log_scale_alpha NaN", [(I2 + "attention.log_scale_alpha", f32(NAN))]),
    (INKLING, "qk_clip NaN", [(I2 + "attention.qk_clip", f32(NAN))]),
    (INKLING, "qk_clip 0", [(I2 + "attention.qk_clip", f32(0.0))]),
    (INKLING, "relative_clip -8", [(I2 + "attention.relative_clip", f32(-8.0))]),
    (INKLING, "situ_beta inf", [(I2 + "activation.situ_beta", f32(INF))]),
    (INKLING, "situ_linear_beta 0", [(I2 + "activation.situ_linear_beta", f32(0.0))]),
    (INKLING, "expert_weights_scale NaN", [(I2 + "expert_weights_scale", f32(NAN))]),
    (INKLING, "final_logit_softcapping NaN", [(I2 + "final_logit_softcapping", f32(NAN))]),
    (INKLING, "rms_epsilon 0", [(I2 + "attention.layer_norm_rms_epsilon", f32(0.0))]),
    (INKLING, "vocab_size_unpadded 0", [(I2 + "vocab_size_unpadded", u32(0))]),
    (INKLING, "vocab_size_unpadded past the padding", [(I2 + "vocab_size_unpadded", u32(201025))]),
    (INKLING, "vocab_size not the embedding's rows", [(I2 + "vocab_size", u32(201023))]),
    (INKLING, "expert_count 0", [(I2 + "expert_count", u32(0))]),
    (INKLING, "expert_count 2^32-1", [(I2 + "expert_count", u32(2**32 - 1))]),
    (INKLING, "expert_used_count 129", [(I2 + "expert_used_count", u32(129))]),
    (INKLING, "expert_used_count 0", [(I2 + "expert_used_count", u32(0))]),
    (INKLING, "expert_feed_forward_length 2^31", [(I2 + "expert_feed_forward_length", u32(2**31))]),
    (INKLING, "head_count differs on one layer", [(I2 + "attention.head_count", element(7, 16))]),
    (INKLING, "head_count_kv 7 (non-dividing)", [(I2 + "attention.head_count_kv", arr(I32, [7] * 24))]),
    (INKLING, "head_count_kv 0", [(I2 + "attention.head_count_kv", arr(I32, [0] * 24))]),
    (INKLING, "head_count_kv -1", [(I2 + "attention.head_count_kv", arr(I32, [-1] * 24))]),
    (INKLING, "key_length 96", [(I2 + "attention.key_length", u32(96)), (I2 + "attention.value_length", u32(96)),
                                (I2 + "attention.key_length_swa", u32(96)), (I2 + "attention.value_length_swa", u32(96))]),
    (INKLING, "value_length_swa differs", [(I2 + "attention.value_length_swa", u32(64))]),
    (INKLING, "rope.dimension_count 128", [(I2 + "rope.dimension_count", u32(128))]),
    (INKLING, "loop.start 0", [(I2 + "loop.start", u32(0))]),
    (INKLING, "loop.start 7 (not a block start)", [(I2 + "loop.start", u32(7))]),
    (INKLING, "loop.start past the end", [(I2 + "loop.start", u32(18))]),
    (INKLING, "loop.end 30 (past the layers)", [(I2 + "loop.end", u32(30))]),
    (INKLING, "loop.count 1 (fixed loop)", [(I2 + "loop.count", u32(1))]),
    (INKLING, "loop.count 2^32-1 (slots)", [(I2 + "loop.count", u32(2**32 - 1))]),
    (INKLING, "loop.count 42 (516 slots)", [(I2 + "loop.count", u32(42))]),
    (INKLING, "loop.gate_rank 0", [(I2 + "loop.gate_rank", u32(0))]),
    (INKLING, "loop.gate_rank 2^31", [(I2 + "loop.gate_rank", u32(2**31))]),
    (INKLING, "block_count 23 (pattern length)", [(I2 + "block_count", u32(23))]),
    (INKLING, "block_count 2^32-1", [(I2 + "block_count", u32(2**32 - 1))]),
    (INKLING, "context_length 0", [(I2 + "context_length", u32(0))]),
    (INKLING, "embedding_length 2^31", [(I2 + "embedding_length", u32(2**31))]),
]


def run(brisk, path, gpu):
    command = [brisk, "generate", str(path), "-p", "hi", "-n", "1"] + (["--gpu"] if gpu else [])
    env = dict(os.environ, BRISK_NO_MEMORY_CHECK="1")
    try:
        r = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT, env=env)
    except subprocess.TimeoutExpired:
        return None, "timed out"
    return r.returncode, r.stderr


def main():
    args = sys.argv[1:]
    gpu = "--gpu" in args
    only = next((a.split("=", 1)[1] for a in args if a.startswith("--only=")), None)
    rest = [a for a in args if not a.startswith("--")]
    brisk = rest[0] if rest else str(ROOT / "rust" / "target" / "debug" / "brisk")
    failures = 0
    count = 0
    with tempfile.TemporaryDirectory(prefix="brisk-malformed-") as tmp:
        parsed = {}
        for model, name, edits in CASES:
            if only is not None and only not in name and only not in model:
                continue
            source = MODELS / model
            if not source.exists():
                print(f"skip  {model}: {name} (model not present)")
                continue
            if model not in parsed:
                parsed[model] = Gguf(source)
            g = Gguf.__new__(Gguf)
            g.__dict__ = dict(parsed[model].__dict__, entries=[list(e) for e in parsed[model].entries])
            for key, edit in edits:
                apply(g, key, edit)
            path = pathlib.Path(tmp) / ("case-" + model)
            g.write(path)
            code, stderr = run(brisk, path, gpu)
            path.unlink()
            count += 1
            last = stderr.strip().splitlines()[-1] if stderr.strip() else "(no output)"
            sanitized = any(mark in stderr for mark in SANITIZER_MARKS)
            ok = code == 1 and last.startswith("error: ") and not sanitized
            if not ok:
                failures += 1
                detail = "timed out" if code is None else f"exit {code}" + (", panic or sanitizer report" if sanitized else "")
                print(f"FAIL  {model}: {name}: {detail}\n{stderr[-4000:]}")
            else:
                print(f"ok    {model}: {name}: {last}")
    print(f"{count - failures} of {count} cases failed cleanly" + ("" if failures == 0 else f"; {failures} did not"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
