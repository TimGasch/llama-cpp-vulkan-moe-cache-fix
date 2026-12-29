# Results

Hardware: AMD Radeon RX 7800 XT 16 GB (driver 26.12.1, LLPC), Ryzen 5 7500F, 32 GB DDR5, Windows 11. MSVC 19.44, Release, Vulkan. `-c 8192 -np 1 -b 2048 -ub 512`, temperature 0, 128 tokens per answer. All values are measured, the raw data is in [../results/](../results).

"base" is llama.cpp `3234c400b`, "fix" is the same with the patch.

## Qwen4 35B-A3B UD-IQ4_XS, 32 expert layers in RAM

`-ncmoe 32 -lm none`, 3 repeats of 5 prompts. pp is prompt processing of the 4701 token prompt, gen is the mean of all 15 requests.

| cache MiB | build | result | slots | load s | pp t/s | gen t/s [min-max] | VRAM MiB | RAM MiB | tokens equal to base |
|---|---|---|---|---|---|---|---|---|---|
| 4000 | base | ok | 2460 | 13.4 | 844 | 49.56 [46.69-53.37] | 10293 | 14462 | - |
| 4000 | fix | ok | 2460 | 13.2 | 848 | 49.51 [46.97-53.78] | 10293 | 14464 | 15/15 |
| 5700 | base | ok | 3506 | 12.7 | 980 | 51.21 [48.27-54.62] | 11996 | 14400 | - |
| 5700 | fix | ok | 3506 | 14.1 | 979 | 51.11 [47.99-54.66] | 11996 | 14400 | 15/15 |
| auto (6890) | base | fails | - | - | - | - | - | - | - |
| auto (6890) | fix | ok | 2119+2119 | 14.0 | 1036 | 52.43 [49.23-55.38] | 13190 | 14401 | 15/15 |
| 6500 | base | fails | - | - | - | - | - | - | - |
| 6500 | fix | ok | 1999+1999 | 12.9 | 1019 | 51.77 [48.91-55.10] | 12798 | 14400 | 15/15 |
| 7000 | base | fails | - | - | - | - | - | - | - |
| 7000 | fix | ok | 2152+2153 | 12.9 | 1045 | 52.24 [49.09-55.31] | 13300 | 14399 | 15/15 |

Where base does not load, "equal to base" compares with the base run at 4000 MiB. "auto" is `--moe-cache-fit --fit-target 2560 --moe-cache-host-mib 0`.

A second, independent pass (fix first, then base), pp / gen in t/s:

| cache MiB | base | fix |
|---|---|---|
| 4000 | 902 / 48.24 | 904 / 48.28 |
| 5700 | 977 / 50.12 | 974 / 49.80 |

The two passes differ more from each other than base and fix differ within one pass.

## Cost of the split

Same cache size (5700 MiB), with the limit lowered through `LLAMA_MOE_CACHE_MAX_ALLOC_SIZE`:

| limit | groups for the 32 layers | pp t/s | gen t/s | tokens equal to base |
|---|---|---|---|---|
| none | 1 | 974 | 49.80 | 15/15 |
| 1024 MiB | 2 | 975 | 49.68 | 15/15 |
| 512 MiB | 4 | 974 | 49.95 | 15/15 |

## Qwen4, all experts in RAM

`-cmoe`, automatic size (10218 MiB), direct I/O, 5 prompts once.

| build | result | pp t/s | gen t/s | VRAM MiB | RAM MiB | ready s |
|---|---|---|---|---|---|---|
| base | fails (3340 MiB buffer) | - | - | - | - | - |
| fix | ok, 2 groups | 206 | 18.98 | 13348 | 2893 | 11.3 |
| #33327 | ok | 209 | 19.18 | 13348 | 2893 | 12.7 |

## NemoChonk 95B-A7B UD-IQ2_XXS

A second model with mixed quantizations (IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS) and 28 expert layers. `-cmoe`, direct I/O, 4 short prompts twice.

| cache MiB | build | gen t/s | VRAM MiB | ready s |
|---|---|---|---|---|
| 4000 | base / fix / #33327 | 18.10 / 18.19 / 17.80 | 8447 / 8447 / 8443 | 14.4 / 13.2 / 20.3 |
| auto (8137) | base / fix / #33327 | 23.18 / 23.11 / 22.95 | 12636 / 12636 / 12633 | 11.2 / 11.2 / 19.9 |
| 9000 | base / fix / #33327 | 23.87 / 23.91 / 23.64 | 13507 / 13507 / 13505 | 10.2 / 10.2 / 19.3 |
| 9000, Vulkan reports 1 GiB | base | fails (1763 MiB buffer) | - | - |
| 9000, Vulkan reports 1 GiB | fix | 25.96 | 13464 | 10.2 |
| 9000, limit 1 GiB by environment variable | fix | 26.06 | 13463 | 10.2 |

- With the real driver limits this model does **not** fail on this card: no bank reaches 2 GiB at a size that fits in VRAM. The failure was only produced by setting `GGML_VK_FORCE_MAX_BUFFER_SIZE` and `GGML_VK_FORCE_MAX_ALLOCATION_SIZE` to 1 GiB.
- The outputs of this model are not bit reproducible in the base build already. Every output of the fix at 9000 MiB (normal, repeated, split) was also produced by a base run.
- Long prompts were not measured with this model.

## The pull requests

On the Qwen4 runs above, #33327 loads all sizes with about the same speed. Its tokens differ from today's base in 12 of 15 requests, but that comes from its older base commit: the commit that it starts from (`3eb48dc7e`) gives exactly the same outputs.

#31139 fails on Qwen4 with an unknown tokenizer. With `--override-kv tokenizer.ggml.pre=str:qwen35` it loads at 4000, 6500 and 7000 MiB (gen 39.7, 40.5, 40.4 t/s). These numbers are from a much older base and only comparable with each other.

## Regression tests

The patch adds to `tests/test-moe-cache-ops.cpp`:

- `split plan`: checks the split arithmetic over many parameter combinations, needs no GPU.
- `split, limit=0 / 8 / 4 / 2 MiB`: a synthetic model, compares the logits with the CPU, checks the number of groups and slots and that every bank is below the limit.

| run | result |
|---|---|
| `test-moe-cache-ops`, patched, Vulkan | 5 passed, 0 failed (the other cases are not supported without CUDA) |
| same, with the split disabled | 2 passed, 3 failed: "bank of 16711680 bytes is above the limit" |
| same, with a simulated backend without size limit (like CUDA) | 8 passed, 0 failed |
| `test-llama-archs`, base | 462 of 462 passed (random seed 2000331360) |
| `test-llama-archs`, fix | 461 of 462, `clover_moe` on Vulkan (random seed 2545452787) |
| `test-llama-archs -a clover_moe -s 2545452787` | fails identically on base and fix |

Not run: the complete `ctest` suite.
