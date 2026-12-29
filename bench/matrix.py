"""Run a list of benchmark configurations with run.py, one after the other.

usage: python -I matrix.py <group> [--force]

The builds are interleaved per configuration, so a drift of the machine hits all of them alike.
A run whose logs/<tag>.json exists is skipped, and so is a build that does not exist.

Environment: QWEN4_GGUF and NEMO_GGUF are the models, LLAMA_BUILDS is the directory that holds the worktrees
wt-base, wt-fix, ... (default: the repository).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QWEN4 = os.environ.get("QWEN4_GGUF", "")
NEMO = os.environ.get("NEMO_GGUF", "")
BUILDS = {name: str(Path(os.environ.get("LLAMA_BUILDS", ROOT)) / f"wt-{name}" / "build") for name in ("base", "fix", "pr33327", "pr31139", "mb33327")}
COMMON = ["-c", "8192", "-np", "1", "-b", "2048", "-ub", "512", "--cache-ram", "0"]


# the watchdog stopped below 2.5 GB free. Mapped weights stay in the working set once read, also those of the GPU,
# so Qwen4 keeps 32 of 40 expert layers in RAM (13.4 GiB) and loads without mmap (-lm none)
def manual(mib, ncmoe=32):
    return ["-ncmoe", str(ncmoe), "--moe-cache-mib", str(mib)]


# no host tier: fit would pin up to 15 GB of RAM
FIT = ["--fit-target", "2560", "--moe-cache-host-mib", "0", "--moe-cache-fit"]
ALL = ["base", "fix", "pr33327", "pr31139"]


def configs(model, name, sizes, builds, reps=3, ncmoe=32, env=()):
    for size in sizes:
        args = (["-ncmoe", str(ncmoe)] + FIT) if size == "fit" else manual(size, ncmoe)
        args = args + ["-lm", "none"]
        for b in builds:
            yield f"{b}-{name}-{size}", BUILDS[b], ["-m", model] + args + COMMON, reps, list(env)


def group(name):
    if name == "qwen4":
        yield from configs(QWEN4, "qwen4", [4000, 5700, "fit", 6500, 7000], ALL)
    elif name == "qwen4-pr33327-extra":
        # PR 33327 predates --moe-cache-host-mib, and mb33327 is the commit that it starts from
        fit = ["--fit-target", "2560", "--moe-cache-fit"]
        yield "pr33327-qwen4-fit", BUILDS["pr33327"], ["-m", QWEN4, "-ncmoe", "32"] + fit + ["-lm", "none"] + COMMON, 3, []
        yield from configs(QWEN4, "qwen4", [4000, 5700], ["mb33327"])
    elif name == "qwen4-split":
        # the cost of the split: the same cache size, split because of a lower limit
        for limit in (1024, 512):
            yield (f"fix-qwen4-5700-limit{limit}", BUILDS["fix"], ["-m", QWEN4] + manual(5700) + ["-lm", "none"] + COMMON, 3,
                   [f"LLAMA_MOE_CACHE_MAX_ALLOC_SIZE={limit << 20}"])
    elif name == "qwen4-again":
        # a second process of each, in the opposite order
        yield from configs(QWEN4, "qwen4-again", [4000, 5700], ["fix", "base"])
    elif name == "qwen4-cmoe":
        # all experts in RAM as in the report, read with direct I/O so that they do not fill the RAM
        for b, fit in (("base", FIT), ("fix", FIT), ("pr33327", ["--fit-target", "2560", "--moe-cache-fit"])):
            yield (f"{b}-qwen4-cmoe-fit", BUILDS[b], ["-m", QWEN4, "-cmoe"] + fit + COMMON, 1,
                   ["LLAMA_MOE_CACHE_DIRECT_IO=1"])
    elif name == "qwen4-pr31139":
        # PR 31139 predates the pre-tokenizer of Qwen4, so it tokenizes like Qwen3.5: compare only its own runs
        override = ["--override-kv", "tokenizer.ggml.pre=str:qwen35"]
        for size in (4000, 6500, 7000):
            yield (f"pr31139-qwen4pre-{size}", BUILDS["pr31139"], ["-m", QWEN4] + manual(size) + override + ["-lm", "none"] + COMMON, 2, [])
    elif name == "nemo":
        # a temporary copy on the SSD: all experts in RAM, read with direct I/O, short prompts only
        for size in (4000, "fit", 9000):
            for b in ("base", "fix", "pr33327"):
                host = [] if b == "pr33327" else ["--moe-cache-host-mib", "0"]
                args = ["--fit-target", "3072", "--moe-cache-fit"] if size == "fit" else ["--moe-cache-mib", str(size)]
                yield (f"{b}-nemo-{size}", BUILDS[b], ["-m", NEMO, "-cmoe"] + args + host + COMMON, 2,
                       ["LLAMA_MOE_CACHE_DIRECT_IO=1"])
    elif name == "nemo-forced":
        # the Vulkan backend made to report 1 GiB for both limits
        env = ["LLAMA_MOE_CACHE_DIRECT_IO=1", f"GGML_VK_FORCE_MAX_BUFFER_SIZE={1 << 30}", f"GGML_VK_FORCE_MAX_ALLOCATION_SIZE={1 << 30}"]
        for b in ("base", "fix"):
            yield (f"{b}-nemo-force1g-9000", BUILDS[b], ["-m", NEMO, "-cmoe", "--moe-cache-mib", "9000",
                   "--moe-cache-host-mib", "0"] + COMMON, 2, env)
    else:
        raise SystemExit(f"unknown group {name}")


def main():
    force = "--force" in sys.argv
    for tag, build, args, reps, env in group(sys.argv[1]):
        out = ROOT / "logs" / f"{tag}.json"
        if out.exists() and not force:
            continue
        if not (Path(build) / "bin" / "llama-server.exe").exists():
            print(f"{tag}: skipped, no build in {build}")
            continue
        if not Path(args[args.index("-m") + 1]).is_file():
            raise SystemExit(f"{tag}: model not found, set QWEN4_GGUF or NEMO_GGUF")
        extra = [x for e in env for x in ("--env", e)]
        if "-nemo-" in tag:
            extra += ["--prompts", str(HERE / "prompts-short.json")]
        cmd = [sys.executable, "-I", str(HERE / "run.py"), tag, build, "--reps", str(reps)] + extra + ["--"] + args
        subprocess.run(cmd)
        sys.stdout.flush()
        res = json.loads(out.read_text(encoding="utf8"))
        # exit codes of the watchdog that was used here: gave up, stopped, locked
        if res["exit"] in (75, 76, 77):
            raise SystemExit(f"the wrapper stopped or refused {tag}, see its log")
        if res["exit"] != 0 and not res.get("stopped_by_runner"):
            print("  " + "\n  ".join(ln for ln in res["log_lines"] if "failed" in ln or "rror" in ln)[:1500])


if __name__ == "__main__":
    main()
