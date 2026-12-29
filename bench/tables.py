"""Markdown tables of the runs in logs/*.json.

usage: python -I tables.py <config>...    e.g. qwen4-4000 qwen4-5700 qwen4-fit
Each config names the runs <build>-<config> of the builds base, fix, pr33327, pr31139 and mb33327.
BENCH_LOGS selects the directory, for example BENCH_LOGS=results for the measurements of this repository.
"""
import json
import os
import re
import sys
from pathlib import Path

LOGS = Path(os.environ.get("BENCH_LOGS") or Path(__file__).resolve().parent.parent / "logs")
BUILDS = ["base", "fix", "pr33327", "pr31139", "mb33327"]


def load(tag):
    p = LOGS / f"{tag}.json"
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else None


def server_log(tag):
    return (LOGS / f"{tag}.log").read_text(encoding="utf8", errors="replace")


def stamp(text, pattern):
    """Seconds of the server's timestamp (m.ss.mmm.uuu) of the first line that has pattern."""
    for ln in text.splitlines():
        if re.search(pattern, ln):
            m = re.match(r"(\d+)\.(\d\d)\.(\d{3})", ln)
            if m:
                return int(m[1]) * 60 + int(m[2]) + int(m[3]) / 1000
    return None


def mean(xs):
    return sum(xs) / len(xs)


def outcome(r, log):
    if r["requests"]:
        return "ok" if r.get("stopped_by_runner") else f"exit {r['exit']}"
    m = re.search(r"allocation of size (\d+) failed", log)
    if m:
        return f"fails: {int(m[1]) / 2**20:.0f} MiB buffer"
    return f"fails: exit {r['exit']}"


def main():
    print("| config | build | result | cache MiB | slots | load s | pp long t/s | gen t/s (mean [min-max]) | VRAM MiB | RAM peak MiB | same tokens as base |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for cfg in sys.argv[1:]:
        base = load(f"base-{cfg}")
        for b in BUILDS:
            r = load(f"{b}-{cfg}")
            if r is None:
                continue
            log = server_log(f"{b}-{cfg}")
            size = re.findall(r"MoE cache size =\s+([\d.]+) MiB", log)
            slots = [int(x) for x in re.findall(r"layers, \S+:\s+(\d+) slots", log)]
            reqs = r["requests"]
            if not reqs:
                print(f"| {cfg} | {b} | {outcome(r, log)} | - | - | - | - | - | - | - | - |")
                continue
            # the server prints "listening" or "model loaded" once the context exists
            load_s = stamp(log, r"model loaded|server is listening|HTTP server is listening")
            gen = [x["gen_tps"] for x in reqs]
            long_pp = [x["prompt_tps"] for x in reqs if x["prompt"] == "long"]
            same = "-"
            if base and base["requests"] and b != "base":
                ref = {(x["rep"], x["prompt"]): x["tokens"] for x in base["requests"]}
                eq = [x["tokens"] == ref.get((x["rep"], x["prompt"])) for x in reqs if (x["rep"], x["prompt"]) in ref]
                same = f"{sum(eq)}/{len(eq)}"
            print(f"| {cfg} | {b} | {outcome(r, log)} | {size[0] if size else '?'} | {'+'.join(map(str, slots))} | "
                  f"{load_s if load_s is not None else r.get('ready_s')} | {mean(long_pp) if long_pp else 0:.0f} | "
                  f"{mean(gen):.2f} [{min(gen):.2f}-{max(gen):.2f}] | {r['peak_MiB']['vram']} | {r['peak_MiB']['working_set']} | {same} |")
    print()
    print("Per prompt (mean of the repeats, t/s):")
    print()
    print("| config | build | prompt | prompt tokens | pp t/s | gen t/s | repeats identical |")
    print("|---|---|---|---|---|---|---|")
    for cfg in sys.argv[1:]:
        for b in BUILDS:
            r = load(f"{b}-{cfg}")
            if not r or not r["requests"]:
                continue
            for name in dict.fromkeys(x["prompt"] for x in r["requests"]):
                rs = [x for x in r["requests"] if x["prompt"] == name]
                print(f"| {cfg} | {b} | {name} | {rs[0]['prompt_n']} | {mean([x['prompt_tps'] for x in rs]):.1f} | "
                      f"{mean([x['gen_tps'] for x in rs]):.2f} | {all(x['tokens'] == rs[0]['tokens'] for x in rs)} |")


if __name__ == "__main__":
    main()
