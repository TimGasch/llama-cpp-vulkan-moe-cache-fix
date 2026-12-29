# Analysis

## Root cause

1. With `-cmoe` or `-ncmoe` the experts stay in host memory. The MoE cache (`src/llama-moe-cache.cpp`) keeps the most used ones on the GPU in "bank" tensors: one bank for each expert tensor and each group of layers with the same expert layout. The layers of a group share one LRU.
2. A bank is one tensor. The banks are allocated with `ggml_backend_alloc_ctx_tensors_from_buft`, which spreads tensors over several buffers, but a single tensor cannot be split. A large bank gets a buffer of its own, however large it is.
3. The cache size (`--moe-cache-mib` or `--moe-cache-fit`) is only checked against the total budget, never against the largest possible size of one allocation.
4. Vulkan rejects buffers above `maxBufferSize` / `maxMemoryAllocationSize`. With the AMD driver 26.12.1 on the RX 7800 XT both are 2 GiB (`maxStorageBufferRange` is 4 GiB - 1).
5. llama.cpp had no way to learn this limit: on Vulkan, `ggml_backend_buft_get_max_size` returns the preferred suballocation block size (1 GiB by default), not the hard limit.

So the total VRAM is not the problem. With Qwen4 and 32 expert layers in RAM, a 5700 MiB cache loads and a 6500 MiB cache fails, because one bank passes 2 GiB.

The report in the issue and a second report there for an RX 9070 show the same error, so it is not specific to one GPU generation.

## Design

- **Limit from the backend.** Vulkan registers `ggml_backend_buft_get_max_alloc_size` in its `ggml_backend_reg_get_proc_address`: the minimum of `maxBufferSize` and `maxMemoryAllocationSize`, and of `maxStorageBufferRange` without 64 bit shader indexing. This adds no member to the buffer type interface. A backend without it falls back to `ggml_backend_buft_get_max_size`.
- **Split by layers.** If a bank of a group does not fit, the layers of the group are split into contiguous parts with their own banks and LRU. The planner takes the fewest parts that hold the most slots. The total budget stays the same, and the extra slots of the added banks come out of it.
- **No change otherwise.** A group whose banks fit is not touched.
- **Override.** `LLAMA_MOE_CACHE_MAX_ALLOC_SIZE=<bytes>` can only lower the limit: for tests, and for a driver that fails below the limit that it reports.

Alternatives that were not taken:

- **Probing with real allocations** costs time at startup, prints driver errors, and a successful probe does not guarantee that the later allocation succeeds.
- **Capping the cache size** at what fits in one allocation throws away capacity that the GPU has.
- **A new buffer type function** is a clean option too, but changes the interface of every backend.

## The open pull requests

State as of 2026-12-29.

| | [#33327](https://github.com/ggml-org/llama.cpp/pull/33327) (inforithmics, draft) | [#31139](https://github.com/ggml-org/llama.cpp/pull/31139) (sasa7812) | this patch |
|---|---|---|---|
| source of the limit | probe allocations, capped at 4 GiB | new buffer type function, default `SIZE_MAX` | proc address, else `get_max_size` |
| backends | Vulkan only | those that implement the function | Vulkan exact, others through `get_max_size` |
| buffer type interface changes | no | yes | no |
| files changed | 1 | 25 | 9 (with test and docs) |
| regression tests | none | none | yes |
| merges with `3234c400b` | no | no | yes |

- #33327 is still a draft. Its author wrote on 2026-12-28 that for some users the probe succeeds and the later allocation still fails. It works on the RX 7800 XT. At 7000 MiB its probe prints a driver error and then uses half of the size. The split by layers in this patch is similar to the one there.
- #31139 waited on the question of how the backend API should report the limit. It is based on an old commit and cannot load Qwen4 (unknown tokenizer). With the tokenizer overridden it loads and splits correctly at 6500 and 7000 MiB.

## Limitations

- Over RPC and virtgpu to a Vulkan host only the preferred size (1 GiB) is known, so groups are split earlier than needed.
- Split groups have separate LRUs, and each added bank costs a few slots.
- If the limit is smaller than what one layer needs, that layer is not cached (with a warning), or loading fails if its experts are not in host memory.
- `scripts/moe-cache-tune.py` does not model the split.
- A driver that fails below the limit that it reports needs the environment variable.
- Tested on an RX 7800 XT on Windows only. Linux, CUDA, Metal and SYCL were not built or tested.

## Open observations

- With the second model (NemoChonk), generation was 7 to 9% **faster** with split banks. Qwen4 showed no difference. The hit rate is practically the same (89.28% unsplit, 89.08% split, 1.7% more uploads). The cause was not investigated, so this is not claimed as a benefit.
- `test-llama-archs` fails for `clover_moe` on Vulkan with seed 2545452787, on the unpatched build in the same way. It is unrelated to this change.
