#!/usr/bin/env python3
"""Non-finite router weights must not send the MoE out of bounds.

A NaN anywhere before the router (a norm weight, the embedding) makes every
expert's probability NaN; the top-k selection must still pick valid, distinct
experts, since the expert index sizes reads of the expert weights. This copies
Qwen4's multi-token prediction head (one MoE layer, 2 GB) with the mixer norm
before its MoE filled with NaN (so the router's input, and its logits, are NaN on
both backends), and with the router itself filled with NaN or +Inf (on the GPU
the router is quantised to Q8_0 at load, which turns NaN weights into zeros),
and drafts with each copy on the CPU and on the GPU (under Metal's shader
validation, which reports out-of-bounds accesses). Each run must finish, and with
greedy sampling the target verifies every guess, so the text must equal the text
generated without a draft.

Usage: python3 tests/nonfinite_router.py [brisk binary]  (default rust/target/release/brisk)
Needs models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf (and its shards) and
models/mtp-Qwen4-35B-A3B-Q8_0.gguf; skips when they are missing.
"""
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from malformed_config import Gguf  # noqa: E402

TRUNK = ROOT / "models" / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
HEAD = ROOT / "models" / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
# (label, tensor, value)
CASES = [
    ("norm-NaN", "blk.40.hc_ffn_norm.weight", float("nan")),
    ("router-NaN", "blk.40.ffn_gate_inp.weight", float("nan")),
    ("router-Inf", "blk.40.ffn_gate_inp.weight", float("inf")),
]
PROMPT = "Write one sentence about the sea."


def tensor_bytes(g, name):
    """The absolute offset and size in bytes of an F32 tensor of the file."""
    buf, pos = g.tensor_index, 0
    for _ in range(g.n_tensors):
        (n,) = struct.unpack_from("<Q", buf, pos)
        tname = buf[pos + 8 : pos + 8 + n].decode()
        pos += 8 + n
        (n_dims,) = struct.unpack_from("<I", buf, pos)
        dims = struct.unpack_from(f"<{n_dims}Q", buf, pos + 4)
        pos += 4 + 8 * n_dims
        ttype, offset = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        if tname == name:
            assert ttype == 0, f"{name} is not F32"
            return g.data_start + offset, 4 * math.prod(dims)
    raise SystemExit(f"{name} not found")


def generate(brisk, draft, gpu):
    cmd = [str(brisk), "generate", str(TRUNK), "-p", PROMPT, "-n", "24", "--no-stop", "--temp", "0"]
    if draft:
        cmd += ["--draft", str(draft)]
    if gpu:
        cmd.append("--gpu")
    env = dict(os.environ, BRISK_NO_MEMORY_CHECK="1")
    if gpu:
        env["MTL_SHADER_VALIDATION"] = "1"
    r = subprocess.run(cmd, capture_output=True, env=env, timeout=1800)
    return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")


def main():
    brisk = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "rust" / "target" / "release" / "brisk"
    if not TRUNK.exists() or not HEAD.exists():
        print("nonfinite_router: Qwen4 or its prediction head is missing, skipped")
        return
    g = Gguf(HEAD)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for gpu in (False, True):
            code, reference, err = generate(brisk, None, gpu)
            if code != 0:
                raise SystemExit(f"the run without a draft failed: {err.strip()}")
            for label, tensor, value in CASES:
                head = Path(tmp) / f"head-{label}.gguf"
                if not head.exists():
                    offset, size = tensor_bytes(g, tensor)
                    shutil.copyfile(HEAD, head)
                    with open(head, "r+b") as f:
                        f.seek(offset)
                        f.write(struct.pack("<f", value) * (size // 4))
                code, text, err = generate(brisk, head, gpu)
                where = "GPU" if gpu else "CPU"
                problems = [l for l in err.splitlines() if "Invalid device" in l or "validation" in l.lower()
                            and "Enabled" not in l]
                if code != 0 or problems or text != reference:
                    ok = False
                    print(f"FAILED {where}, {label}: exit {code}; {problems[:3] or err.strip()[-300:]}"
                          + ("" if text == reference else f"\n  text differs: {text!r} vs {reference!r}"))
                else:
                    print(f"ok     {where}, {label}: finished, text as without a draft")
    print("nonfinite_router: ok" if ok else "nonfinite_router: FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
