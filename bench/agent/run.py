#!/usr/bin/env python3
"""Runs `brisk agent` on the coding tasks in bench/agent/tasks and checks the results.

For each model and task: the task's fixture is copied to a fresh directory,
`brisk agent --yes` works in it (the task text from task.md), then the task's
hidden tests (hidden/, which the agent never sees) are copied in as .hidden/ and
the check command from task.json runs. Recorded per run: pass/fail, how the
agent ended, steps, tokens evaluated and generated, tool calls, wall time.

    python3 bench/agent/run.py --models qwen4,inkling --work <scratch dir>
    python3 bench/agent/run.py --models qwen4-draft --tasks fix-wordfreq,roman-spec

Models are names below or paths to GGUF files. Writes <out>/results.jsonl (one
line per run, appended), each run's transcript and agent log in <out>/runs/, and
prints a summary table (also <out>/summary.md).
Only the standard library is used.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MODELS = os.path.join(ROOT, "models")

# name -> (model file, extra arguments)
PRESETS = {
    "qwen4": ("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", ["--draft", "none"]),  # the head is the default
    "qwen4-draft": (
        "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        ["--draft", os.path.join(MODELS, "mtp-Qwen4-35B-A3B-Q8_0.gguf")],
    ),
    "qwen4-lookup": ("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", ["--draft", "lookup"]),
    "inkling": ("Inkling-2-Mini-NVFP4.gguf", []),
    "gemma-26b": ("gemma-4-26B-A4B-it-Q4_0.gguf", []),
    "gemma-26b-think": ("gemma-4-26B-A4B-it-Q4_0.gguf", ["--effort", "on"]),
    "inkling-lookup": ("Inkling-2-Mini-NVFP4.gguf", ["--draft", "lookup"]),
    "glimmer": ("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", []),
    "glimmer-high": ("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", ["--effort", "high"]),
    "glimmer-low": ("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", ["--effort", "low"]),
    "qwen3-1.7b": ("Qwen3-1.7B-Q4_K_M.gguf", []),
}


def tasks_in(names):
    root = os.path.join(HERE, "tasks")
    all_tasks = sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "task.json")))
    if names:
        missing = [n for n in names if n not in all_tasks]
        if missing:
            sys.exit(f"unknown tasks: {', '.join(missing)} (have {', '.join(all_tasks)})")
        return names
    return all_tasks


def last_record(log_path, kind):
    found = None
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("type") == kind:
                    found = r
    except OSError:
        pass
    return found


def run_one(brisk, model_name, task, work, out_dir, args, seed):
    preset = PRESETS.get(model_name)
    if preset:
        model_path, extra = os.path.join(MODELS, preset[0]), list(preset[1])
    else:
        model_path, extra = model_name, []
    task_dir = os.path.join(HERE, "tasks", task)
    spec = json.load(open(os.path.join(task_dir, "task.json")))
    project = tempfile.mkdtemp(prefix=f"{task}-", dir=work)
    shutil.copytree(os.path.join(task_dir, "fixture"), project, dirs_exist_ok=True)
    stem = f"{model_name.replace('/', '_')}-{task}-{int(time.time())}"
    runs = os.path.join(out_dir, "runs")
    os.makedirs(runs, exist_ok=True)
    log = os.path.join(runs, stem + ".jsonl")
    transcript = os.path.join(runs, stem + ".out")
    cmd = [brisk, "agent", model_path, "--yes", "--dir", project, "--log", log,
           "--max-steps", str(args.max_steps), "--seed", str(seed), "-f", os.path.join(task_dir, "task.md")]
    if args.gpu:
        cmd.append("--gpu")
    cmd += extra + args.extra
    env = dict(os.environ)
    env["PATH"] = "/opt/homebrew/opt/rustup/bin:" + env.get("PATH", "")  # cargo, for the Rust task
    if args.no_memory_check:
        env["BRISK_NO_MEMORY_CHECK"] = "1"
    start = time.time()
    timed_out = False
    with open(transcript, "wb") as out:
        try:
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                               env=env, timeout=args.timeout)
            code = p.returncode
        except subprocess.TimeoutExpired:
            code, timed_out = None, True
    wall = time.time() - start
    # the hidden tests, then the check
    shutil.copytree(os.path.join(task_dir, "hidden"), os.path.join(project, ".hidden"), dirs_exist_ok=True)
    try:
        check = subprocess.run(spec["check"], shell=True, cwd=project, env=env, capture_output=True, timeout=600)
        passed = check.returncode == 0
        check_out = (check.stdout + check.stderr).decode("utf-8", "replace")[-2000:]
    except subprocess.TimeoutExpired:
        passed, check_out = False, "check timed out"
    end = last_record(log, "end") or {}
    start_rec = last_record(log, "start") or {}
    result = {
        "model": model_name,
        "task": task,
        "kind": spec.get("kind", ""),
        "passed": passed,
        "exit_code": code,
        "timed_out": timed_out,
        "end": end.get("end", "timeout" if timed_out else "crash"),
        "steps": end.get("steps"),
        "prompt_tokens": end.get("prompt_tokens"),
        "generated_tokens": end.get("generated_tokens"),
        "context_used": end.get("context_used"),
        "tool_calls": end.get("tool_calls"),
        "tool_errors": end.get("tool_errors"),
        "gen_seconds": end.get("gen_seconds"),
        "prompt_seconds": end.get("prompt_seconds"),
        "deviation": end.get("deviation"),
        "resyncs": end.get("resyncs"),
        "drafted": end.get("drafted"),
        "accepted": end.get("accepted"),
        "wall_seconds": round(wall, 1),
        "temperature": start_rec.get("temperature"),
        "seed": seed,
        "project": project,
        "log": log,
        "transcript": transcript,
        "check_output": check_out,
    }
    return result


def summarize(results):
    by_model = {}
    for r in results:
        by_model.setdefault(r["model"], []).append(r)
    lines = ["| model | passed | steps (mean) | generated tokens (mean) | context used (mean) | tool calls (mean) | wall s (mean) | gen tok/s | guesses accepted |",
             "|---|---|---|---|---|---|---|---|---|"]

    def mean(rs, key):
        vals = [r[key] for r in rs if isinstance(r.get(key), (int, float))]
        return sum(vals) / len(vals) if vals else float("nan")

    def accepted(rs):
        drafted = sum(r.get("drafted") or 0 for r in rs)
        return f"{sum(r.get('accepted') or 0 for r in rs)}/{drafted}" if drafted else "-"

    for model, rs in by_model.items():
        passed = sum(r["passed"] for r in rs)
        gen = sum(r.get("generated_tokens") or 0 for r in rs)
        gen_s = sum(r.get("gen_seconds") or 0 for r in rs)
        lines.append(
            f"| {model} | {passed}/{len(rs)} | {mean(rs, 'steps'):.1f} | {mean(rs, 'generated_tokens'):.0f} | "
            f"{mean(rs, 'context_used'):.0f} | {mean(rs, 'tool_calls'):.1f} | {mean(rs, 'wall_seconds'):.0f} | "
            f"{gen / gen_s if gen_s else float('nan'):.1f} | {accepted(rs)} |")
    lines.append("")
    lines.append("| model | task | passed | end | steps | generated | context | tool calls (failed) | wall s |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        lines.append(
            f"| {r['model']} | {r['task']} | {'yes' if r['passed'] else 'no'} | {r['end']} | {r['steps']} | "
            f"{r['generated_tokens']} | {r['context_used']} | {r['tool_calls']} ({r['tool_errors']}) | {r['wall_seconds']} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="qwen4,inkling", help="comma-separated names (%s) or GGUF paths" % ", ".join(PRESETS))
    ap.add_argument("--tasks", default="", help="comma-separated task names (default: all)")
    ap.add_argument("--brisk", default=os.path.join(ROOT, "rust", "target", "release", "brisk"))
    ap.add_argument("--work", default=None, help="where the projects are copied (default: a temp dir)")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--repeat", type=int, default=1, help="runs per model and task (seeds 1..n)")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per agent run")
    ap.add_argument("--pause", type=int, default=20, help="seconds between runs (big models: let memory and heat settle)")
    ap.add_argument("--cpu", dest="gpu", action="store_false", help="run on the CPU (default: --gpu)")
    ap.add_argument("--no-memory-check", action="store_true")
    ap.add_argument("extra", nargs="*", help="further arguments for brisk agent (after --)")
    args = ap.parse_args()
    work = args.work or tempfile.mkdtemp(prefix="brisk-agent-bench-")
    os.makedirs(work, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    tasks = tasks_in([t for t in args.tasks.split(",") if t])
    models = [m for m in args.models.split(",") if m]
    results = []
    first = True
    for model in models:
        for seed in range(1, args.repeat + 1):
            for task in tasks:
                if not first and args.pause:
                    time.sleep(args.pause)
                first = False
                print(f"== {model} / {task} (seed {seed})", flush=True)
                r = run_one(args.brisk, model, task, work, args.out, args, seed)
                results.append(r)
                with open(os.path.join(args.out, "results.jsonl"), "a") as f:
                    f.write(json.dumps(r) + "\n")
                print(f"   {'PASS' if r['passed'] else 'FAIL'} | {r['end']} | steps {r['steps']} | generated "
                      f"{r['generated_tokens']} | context {r['context_used']} | {r['wall_seconds']} s", flush=True)
    table = summarize(results)
    print()
    print(table)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()
