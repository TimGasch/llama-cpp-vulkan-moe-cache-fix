# How to reproduce

## What you need

- Windows with Visual Studio 2022 (or the Build Tools), CMake, Ninja, the Vulkan SDK and Python 3
- a GPU whose driver limits one allocation (here: 2 GiB)
- an MoE model in GGUF format that is large enough that one cache tensor passes that limit (here: `Qwen4-35B-A3B-UD-IQ4_XS` from `unsloth/Qwen4-35B-A3B-GGUF`)

## Build

In a new working directory that holds this repository as `llama-cpp-vulkan-moe-cache-fix`:

```powershell
git clone -c core.autocrlf=false https://github.com/ggml-org/llama.cpp
```

```powershell
git -C llama.cpp worktree add ../wt-base 3234c400b
```

```powershell
git -C llama.cpp worktree add -b vulkan-moe-cache-alloc-limit ../wt-fix 3234c400b
```

```powershell
git -C wt-fix am ../llama-cpp-vulkan-moe-cache-fix/patches/0001-llama-split-MoE-cache-groups-that-do-not-fit-in-one-.patch
```

```powershell
.\llama-cpp-vulkan-moe-cache-fix\bench\build.bat "$PWD\wt-base"
```

```powershell
.\llama-cpp-vulkan-moe-cache-fix\bench\build.bat "$PWD\wt-fix"
```

The compared pull requests were built at `9305e695c` (#33327), its merge base `3eb48dc7e` and `9f3968b66` (#31139), in worktrees named `wt-pr33327`, `wt-mb33327` and `wt-pr31139`.

## The failure

```powershell
$m = "path\to\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
```

All experts in RAM, automatic size (chose 11242 MiB here):

```powershell
.\wt-base\build\bin\llama-server.exe -m $m --moe-cache-fit --fit-target 1536 -c 8192 -np 1 -b 2048 -ub 512
```

```
common_moe_cache_fit:   --moe-cache-mib        : 11242 (15371 free - 2015 model - 263 context - 242 compute - 1536 margin - 72, at most the 16973 MiB of host weights)
ggml_vulkan: Device memory allocation of size 3853713408 failed.
ggml_vulkan: Requested buffer size exceeds device buffer size limit: ErrorOutOfDeviceMemory
ggml_backend_buft_alloc_buffer_n_default: failed to allocate Vulkan0 buffer of size 3853713408
llama_init_from_model: failed to initialize the context: failed to allocate buffer for MoE cache
```

Manual size (the patched build loads it):

```powershell
.\wt-base\build\bin\llama-server.exe -m $m -ncmoe 32 -lm none --moe-cache-mib 6500 -c 8192 -np 1 -b 2048 -ub 512 --cache-ram 0
```

Allocations that failed with the unpatched build:

| arguments | bytes |
|---|---|
| `-cmoe --moe-cache-fit --fit-target 2560 --moe-cache-host-mib 0` (direct I/O) | 3502768128 |
| `-ncmoe 32 --moe-cache-fit --fit-target 2560 --moe-cache-host-mib 0` | 2361917440 |
| `-ncmoe 32 --moe-cache-mib 6500` | 2228224000 |
| `-ncmoe 32 --moe-cache-mib 7000` | 2399240192 |

## Benchmarks

`bench/run.py` starts one `llama-server` on 127.0.0.1, sends the prompts and records speed, output tokens and peak memory. `bench/matrix.py` runs the groups of configurations used here.

```powershell
$env:QWEN4_GGUF = $m
```

```powershell
$env:LLAMA_BUILDS = "$PWD"
```

```powershell
python -I .\llama-cpp-vulkan-moe-cache-fix\bench\matrix.py qwen4
```

Groups: `qwen4`, `qwen4-pr33327-extra`, `qwen4-split`, `qwen4-again`, `qwen4-cmoe`, `qwen4-pr31139`, `nemo`, `nemo-forced` (the last two need `NEMO_GGUF`). Builds that do not exist are skipped. New results go to `bench/../logs`.

The tables from the raw data, run in the root of this repository:

```powershell
$env:BENCH_LOGS = "results"; python -I bench\tables.py qwen4-4000 qwen4-5700 qwen4-fit qwen4-6500 qwen4-7000
```

Notes on the setup:

- With 32 GB of RAM, mapped weights filled the working set. The main runs therefore use `-ncmoe 32 -lm none`, and the `-cmoe` runs use `LLAMA_MOE_CACHE_DIRECT_IO=1`.
- The automatic runs use `--moe-cache-host-mib 0`, else the fit pins up to 15 GB of RAM for a host tier.
- The runs of this repository were made with a temperature and memory watchdog around the server. `BENCH_WRAPPER` can hold such a command.
- The benchmarks disable implicit Vulkan layers (`VK_LOADER_LAYERS_DISABLE=~implicit~`).

## Tests

```powershell
.\wt-fix\build\bin\test-moe-cache-ops.exe
```

```powershell
.\wt-fix\build\bin\test-llama-archs.exe -a clover_moe -s 2545452787
```
