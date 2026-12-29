"""Run one llama-server configuration and measure it (Windows only).

usage: python -I run.py <tag> <build dir> [options] -- <llama-server args>

Writes logs/<tag>.log (server output) and logs/<tag>.json (measurements). Binds to 127.0.0.1 only.

BENCH_WRAPPER can hold a command that runs the server, for example a temperature watchdog that ends with "--".
Use forward slashes in it.
"""
import argparse
import ctypes as c
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import urllib.request
from ctypes import wintypes as w
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PORT = 18765

k32 = c.WinDLL("kernel32", use_last_error=True)
psapi = c.WinDLL("psapi", use_last_error=True)
pdh = c.WinDLL("pdh", use_last_error=True)


class ProcEntry(c.Structure):
    _fields_ = [("dwSize", w.DWORD), ("cntUsage", w.DWORD), ("th32ProcessID", w.DWORD), ("th32DefaultHeapID", c.c_size_t),
                ("th32ModuleID", w.DWORD), ("cntThreads", w.DWORD), ("th32ParentProcessID", w.DWORD),
                ("pcPriClassBase", w.LONG), ("dwFlags", w.DWORD), ("szExeFile", c.c_wchar * 260)]


class ProcMem(c.Structure):
    _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD)] + [(n, c.c_size_t) for n in (
        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
        "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]


class FmtValue(c.Structure):
    _fields_ = [("CStatus", w.DWORD), ("value", c.c_longlong)]


class FmtItem(c.Structure):
    _fields_ = [("name", c.c_wchar_p), ("v", FmtValue)]


k32.CreateToolhelp32Snapshot.restype = w.HANDLE
k32.OpenProcess.restype = w.HANDLE
k32.OpenProcess.argtypes = w.DWORD, w.BOOL, w.DWORD
k32.CloseHandle.argtypes = [w.HANDLE]
k32.Process32FirstW.argtypes = w.HANDLE, c.POINTER(ProcEntry)
k32.Process32NextW.argtypes = w.HANDLE, c.POINTER(ProcEntry)
psapi.GetProcessMemoryInfo.argtypes = w.HANDLE, c.POINTER(ProcMem), w.DWORD


def server_pid(parent):
    """The llama-server process `parent`, or the one that was started below it."""
    snap = k32.CreateToolhelp32Snapshot(2, 0)
    e = ProcEntry(dwSize=c.sizeof(ProcEntry))
    procs = {}
    ok = k32.Process32FirstW(snap, c.byref(e))
    while ok:
        procs[e.th32ProcessID] = (e.th32ParentProcessID, e.szExeFile.lower())
        ok = k32.Process32NextW(snap, c.byref(e))
    k32.CloseHandle(snap)
    for pid, (ppid, name) in procs.items():
        if name == "llama-server.exe":
            p = pid
            for _ in range(6):
                if p == parent:
                    return pid
                p = procs.get(p, (0, ""))[0]
    return None


class Sampler(threading.Thread):
    """Peak memory of one process: GPU dedicated/shared (PDH) and host working set/commit."""

    def __init__(self, guard_pid):
        super().__init__(daemon=True)
        self.guard_pid = guard_pid
        self.pid = None
        self.stop = False
        self.peak = dict(vram=0, shared=0, working_set=0, commit=0)
        self.q = c.c_void_p()
        pdh.PdhOpenQueryW(None, 0, c.byref(self.q))
        self.counters = {}
        for key, path in (("vram", r"\GPU Process Memory(*)\Dedicated Usage"), ("shared", r"\GPU Process Memory(*)\Shared Usage")):
            h = c.c_void_p()
            pdh.PdhAddEnglishCounterW(self.q, path, 0, c.byref(h))
            self.counters[key] = h

    def gpu(self, counter):
        size, count = w.DWORD(0), w.DWORD(0)
        pdh.PdhGetFormattedCounterArrayW(counter, 0x400, c.byref(size), c.byref(count), None)
        if not size.value:
            return 0
        buf = c.create_string_buffer(size.value)
        if pdh.PdhGetFormattedCounterArrayW(counter, 0x400, c.byref(size), c.byref(count), buf):
            return 0
        items = c.cast(buf, c.POINTER(FmtItem))
        prefix = f"pid_{self.pid}_"
        return sum(items[i].v.value for i in range(count.value) if items[i].name.startswith(prefix))

    def run(self):
        h = None
        while not self.stop:
            if self.pid is None:
                self.pid = server_pid(self.guard_pid)
                if self.pid:
                    h = k32.OpenProcess(0x1000 | 0x10, False, self.pid)
            if self.pid:
                pdh.PdhCollectQueryData(self.q)
                for key, counter in self.counters.items():
                    self.peak[key] = max(self.peak[key], self.gpu(counter))
                m = ProcMem(cb=c.sizeof(ProcMem))
                if h and psapi.GetProcessMemoryInfo(h, c.byref(m), m.cb):
                    self.peak["working_set"] = max(self.peak["working_set"], m.PeakWorkingSetSize)
                    self.peak["commit"] = max(self.peak["commit"], m.PeakPagefileUsage)
            time.sleep(0.25)
        if h:
            k32.CloseHandle(h)


def http(path, body=None, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("build")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--prompts", default=str(HERE / "prompts.json"))
    ap.add_argument("--env", action="append", default=[])
    argv = sys.argv[1:]
    split = argv.index("--")
    a = ap.parse_args(argv[:split])
    server_args = argv[split + 1:]

    # crashes of the tools must not start Windows error reporting, child processes inherit this
    k32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    env = dict(os.environ, VK_LOADER_LAYERS_DISABLE="~implicit~", DO_NOT_TRACK="1")
    env.update(x.split("=", 1) for x in a.env)

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    log_path = logs / f"{a.tag}.log"
    exe = str(Path(a.build) / "bin" / "llama-server.exe")
    cmd = shlex.split(os.environ.get("BENCH_WRAPPER", "")) + [
           exe, "--host", "127.0.0.1", "--port", str(PORT), "--offline", "-lv", "4"] + server_args
    res = dict(tag=a.tag, exe=exe, args=server_args, env=a.env, reps=a.reps, requests=[])
    log = open(log_path, "w", encoding="utf8", errors="replace")
    log.write("$ " + subprocess.list2cmdline([exe] + server_args) + "\n" + "".join(f"env {x}\n" for x in a.env))
    log.flush()
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    sampler = Sampler(proc.pid)
    sampler.start()
    try:
        while proc.poll() is None:
            try:
                if http("/health", timeout=5).get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.5)
        if proc.poll() is None:
            res["ready_s"] = round(time.time() - t0, 1)
            prompts = json.loads(Path(a.prompts).read_text(encoding="utf8"))
            body = dict(n_predict=a.n_predict, temperature=0, top_k=1, seed=1, cache_prompt=False, return_tokens=True, ignore_eos=True)
            http("/completion", dict(body, prompt=prompts[0]["prompt"], n_predict=16))
            for rep in range(a.reps):
                for p in prompts:
                    r = http("/completion", dict(body, prompt=p["prompt"]))
                    t = r["timings"]
                    res["requests"].append(dict(rep=rep, prompt=p["name"], tokens=r["tokens"], content=r["content"],
                                                prompt_n=t["prompt_n"], prompt_tps=t["prompt_per_second"],
                                                gen_n=t["predicted_n"], gen_tps=t["predicted_per_second"]))
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        sampler.stop = True
        sampler.join()
        if proc.poll() is None and sampler.pid:
            # stop only the server that this script started, gracefully first
            subprocess.run(["taskkill", "/F", "/PID", str(sampler.pid)], capture_output=True)
            res["stopped_by_runner"] = True
        try:
            res["exit"] = proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            res["exit"] = "killed"
        res["wall_s"] = round(time.time() - t0, 1)
        res["peak_MiB"] = {key: round(v / 2**20) for key, v in sampler.peak.items()}
        log.close()
        text = log_path.read_text(encoding="utf8", errors="replace")
        keys = ("MoE cache", "moe_cache", "moe-cache", "failed", "error", "one allocation","ggml_vulkan: Device memory", "too ", "STOPPED", "common_params_fit", "fit:")
        res["log_lines"] = [ln for ln in text.splitlines() if any(k in ln for k in keys)][:80]
        (logs / f"{a.tag}.json").write_text(json.dumps(res, indent=1), encoding="utf8")

    reqs = res["requests"]
    print(f"{a.tag}: exit={res['exit']} ready={res.get('ready_s')}s wall={res['wall_s']}s peak={res['peak_MiB']} {res.get('error', '')}")
    for name in dict.fromkeys(r["prompt"] for r in reqs):
        rs = [r for r in reqs if r["prompt"] == name]
        gen = [r["gen_tps"] for r in rs]
        pp = [r["prompt_tps"] for r in rs]
        same = all(r["tokens"] == rs[0]["tokens"] for r in rs)
        print(f"  {name:8s} prompt_n={rs[0]['prompt_n']:5d} pp={sum(pp)/len(pp):7.1f} t/s  gen={sum(gen)/len(gen):6.2f} t/s "
              f"[{min(gen):.2f}-{max(gen):.2f}]  repeats identical: {same}")


if __name__ == "__main__":
    main()
