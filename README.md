# llama.cpp: fixing the Vulkan MoE expert cache allocation failure

llama.cpp can keep the experts of a Mixture-of-Experts model in system RAM and cache the most used ones in GPU memory (`--moe-cache-mib`, `--moe-cache-fit`). On Vulkan, a large cache fails to load because one tensor of the cache is larger than the largest allocation that the driver allows:

```
ggml_vulkan: Device memory allocation of size 2228224000 failed.
ggml_vulkan: Requested buffer size exceeds device buffer size limit: ErrorOutOfDeviceMemory
llama_init_from_model: failed to initialize the context: failed to allocate buffer for MoE cache
```

This repository holds a patch for [ggml-org/llama.cpp#33817](https://github.com/ggml-org/llama.cpp/issues/33817), its regression tests and the measurements behind it.

**Status (2026-12-29):** not submitted upstream. Based on llama.cpp `3234c400b` (build 13800). Tested on one machine only: RX 7800 XT, Windows 11.

## The fix in short

- The Vulkan backend reports its real size limit for a tensor through `ggml_backend_reg_get_proc_address`. Other backends fall back to `ggml_backend_buft_get_max_size`.
- Only the layer groups whose cache tensor does not fit are split, each part with its own tensors and LRU.
- No hardcoded size, no GPU specific code, no probe allocations, no change to the buffer type interface.

## Results

Qwen4 35B-A3B UD-IQ4_XS, 32 expert layers in RAM, generation speed in tokens per second (mean of 15 requests, greedy):

| cache | unpatched | patched |
|---|---|---|
| 4000 MiB | 49.6 | 49.5 |
| 5700 MiB | 51.2 | 51.1 |
| 6500 MiB | fails to load | 51.8 |
| 7000 MiB | fails to load | 52.2 |
| automatic (6890 MiB) | fails to load | 52.4 |

All outputs of the patched build are token identical to the unpatched build. All tables, including a second model and two open pull requests, are in [docs/results.md](docs/results.md).

## Apply the patch

```powershell
git clone -c core.autocrlf=false https://github.com/ggml-org/llama.cpp
```

```powershell
git -C llama.cpp checkout -b vulkan-moe-cache-alloc-limit 3234c400b
```

```powershell
git -C llama.cpp am ../patches/0001-llama-split-MoE-cache-groups-that-do-not-fit-in-one-.patch
```

The commands assume that you run them in the root of this repository. Then build llama.cpp with `-DGGML_VULKAN=ON` as usual.

## Contents

| path | what |
|---|---|
| [patches/](patches) | the change as a `git format-patch` file |
| [docs/analysis.md](docs/analysis.md) | root cause, design, comparison with the open pull requests, limitations |
| [docs/results.md](docs/results.md) | benchmark and test results |
| [docs/reproduce.md](docs/reproduce.md) | how to reproduce the failure and the measurements |
| [bench/](bench) | build and benchmark scripts (Windows) |
| [results/](results) | raw measurements and server logs, local paths replaced by placeholders |

## How this was made

The analysis, the code, the tests, the measurements and these documents were produced with Claude Sonnet 5.6 (Claude Code) on the author's PC. If you want to use the patch upstream, read the llama.cpp rules on AI assisted contributions first (`AGENTS.md`, `CONTRIBUTING.md`).

## License

MIT, the same as llama.cpp, see [LICENSE](LICENSE). The patch is a change to llama.cpp.
