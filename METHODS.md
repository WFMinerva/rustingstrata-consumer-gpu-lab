# Reproducing the Windows runs

Uses RustingStrata by Vasyl Trefilov. This is an independent end-user experiment. Supply your own verified binaries, weights, projector, driver and NVRTC. See the [upstream terms](https://github.com/RustingStudio/RustingStrata/blob/v1.8.8/LICENSE.md) and the applicable model terms.

## Reference machine

Windows 11 Pro build 26300, Intel Core i5-14600KF, 32 GiB RAM, NVIDIA driver 621.47, CUDA backend with `nvrtc64_130_0.dll`. Logical CUDA order was fixed to GeForce RTX 4060 Ti 8 GB (Ada, sm_89) then GeForce RTX 2070 8 GB (Turing, sm_75). The first board also served the desktop. These boards have separate memory budgets. Check the engine log for the device order and CUDA backend. A Vulkan fallback is a different experiment.

| Artifact | SHA-256 |
|---|---|
| [Windows x86-64 v1.8.5](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.8.5) | `9988cb98f873c40720678b77f9505559ba7e0252242c64b3857cdf6f88746bd7` |
| [Windows x86-64 v1.8.7](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.8.7) | `bf008d5cb0a4659f7d340928f934a3453ec6d4c1d42311a990896bc695cef919` |
| [Windows x86-64 v1.8.8](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.8.8) | `7f9540076886255edeb8fc82a15295bb688ce1fd23b2cc4015673e353f1d4e5a` |
| Qwen4-35B-A3B-Heretic-IQ4_XS.gguf | `18f660bca2aa31c420456e64ff149ea22e19bcdc5bf503e8fe0e83f2128b5c00` |
| mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |
| Unsloth Qwen4-35B-A3B-UD-IQ4_XS, shard 1 of 2 | `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832` |
| Same, shard 2 of 2 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| NVRTC DLL | `1133228acd9d3d44fb0ad38a24d22049eb1139b151eaa453d594c8b49be5e890` |

The Unsloth [base-model quantization](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) is a separate text-only check. Select the first shard with the second alongside it. Both runs keep the same server alias and load the same projection for footprint consistency. No visual compatibility claim follows. Compare the toggle within each checkpoint. UD-IQ4_XS and IQ4_XS can have different tensor choices.

## Start small

Python 3.12.13 was used. From this folder run the following commands without a model. Only live client runs require EvalScope.

```powershell
python -B test_public.py
python -B summarize.py
python -B replay.py curve --auto
python -B replay.py grid0 --out work/grid-preview
```

The preview exports synthetic requests, answers and the server argument plan. All output directories must be new. The preview writes no credentials. The images use only integer blocks, procedural glyphs and the standard library. Compression can vary across zlib builds. Prefer the included PNG files as the reference bytes.

## Run against your own server

Use a fresh PowerShell session, an unused loopback port on a machine you control and an isolated Python environment. Close competing inference servers first. Check free RAM, commit headroom and both boards. The example client does not include the workstation's resource supervisor. Start with a preview. Pass --measure only when you are ready to load the model.

```powershell
python -m venv .venv
$python = (Resolve-Path .venv/Scripts/python.exe).Path
& $python -m pip install -r requirements.txt
$engine = Read-Host 'Full path to verified RustingStrata executable'
$model = Read-Host 'Full path to the GGUF or first shard'
$vision = Read-Host 'Full path to the BF16 projector'
$env:CUDA_VISIBLE_DEVICES = '0,1'
$files = @('--engine',$engine,'--model',$model,'--vision',$vision)
& $python -B serve.py curve @files --profile work/d1-server --measure work/d1
& $python -B serve.py curve @files --profile work/a2-server --measure work/a2 --auto
```

Use new paths each time. In measurement mode the launcher creates a disposable key, checks readiness and selected options, calls the client, requests unloading and stops its own child. Read each run's metrics.csv and inspect the console for backend, split, buffers and expert counts. The client alone can use an existing loopback server via replay.py --run with matching STRATA_API_KEY and --port. It trusts your server configuration. For energy, run python power.py power.csv --seconds 600 in another terminal on the same Windows machine before the run, then add --power power.csv to serve.py. The sampler must cover the last response. Local EvalScope folders and logs may contain credentials. Keep them private. Read only your own just-created benchmark database.

## Matrix and ordering

All launches used one slot, one request at a time, streaming EvalScope perf 1.15.0, OpenAI-compatible chat completions, line_by_line input, benchmark warmup count 0. A separate 31-token question opens each block and is excluded from the measured counts. Each block uses a new server profile. Engine startup, shader compilation and the explicit warm request are outside request totals. Earlier lab runs could reuse verified compiled kernels. A fresh profile can compile on first use.

Baseline flags are printed by `replay.py`. Context 131072, chunk 1792, short 32, threads 4, split 75/25, K q8, V q4, MTP 1, RAM cache 0, idle unload 600 s, CUDA spin. Force sampling at temperature 1, top-p 0.95, top-k 20, min-p 0, seed 42, low reasoning. Fixed and parity use temperature 0 and MTP 0. Server ceiling 16384, per-request limits 2048 for tables and cache, 512 for fixed, 1024 for grids. An unset toggle means no variable for that feature. The launcher clears inherited Strata tuning variables except the API key and NVRTC location.

| Group | Procedure |
|---|---|
| curve | 1.8.8 unset, auto, auto, unset, unset, auto. Then 1.8.5 unset once, then 1.8.8 auto and unset. Use `--auto` only on auto arms. Seven increasing lengths per launch. Different inventory headers prevent reuse. |
| stock | Same as curve with the Unsloth weights. One unset and one auto launch, three lengths each. |
| turbo | Same as stock but using the original Heretic weights and turbo4 for both K and V. |
| fixed | 1.8.8 unset, `--ple`, `--ple`, unset. Always `--fixed-experts` at the server. Four short prompts and two with a shared long prefix. |
| grid0 … grid3 | Two versions per block. 1.8.7 first on blocks 0 and 3. 1.8.8 first on blocks 1 and 2. Each version sees all 112 distinct images once, paired in the same order within a block. |
| split | 1.8.8 unset. Pass `--split 80,20` then 75,25, 85,15 and 92,8 on separate launches. Same three lengths. Same benchmark working-set cap on all four. |
| cache0, cache1 | Same nine scripted requests with growing history. The second launch inserts unrelated title-like requests just before turns 2, 5, 8 (zero-based). Follow-ups use canonical assistant text to hold inputs constant. |
| parity | As fixed, with three shorter-answer inventory tasks (230, 590 and 1,260 rows). |

Launches d1 through d4 (d1, a2, a3, d4) used OS-managed working sets. Use --bounded on all remaining launches, including o7. This sets a per-server Windows working set ceiling of 11,776 MiB and restricts client numerical libraries to one thread. The ceiling can bind on vision and split runs. Each QSA pair used the same policy on both sides. The fourth pair was added after a slow third pair, with order reversed. No runs were dropped for poor performance.

The initial turbo4 auto launch was interrupted by a desktop update during its final prefill. We restarted the entire block. A separate attempt to align expert counts with an explicit 1280/512 MiB VRAM margin failed five of ten requests including warmup in the denominator. The engine refused a 4 MiB allocation with 607 MiB free on the primary device. The experiment stopped there. Neither incomplete block is in the tables. The parity comparison therefore retains different expert counts.

## How to read the exports

- [requests.csv](results/requests.csv) contains all new requests, including `warm`. First is client time to first SSE chunk, which may precede visible text. Total is client latency. Prompt is `prompt_n + cache_n`. Output includes reasoning. Prefill and decode rates come from the server's timings. Fixed hashes use trimmed UTF-8 visible and reasoning streams independently. Fingerprints are sensitive to formatting. Fixed passes mean reaching the output cap only.
- Inventory scoring extracts ordered `Q` plus five digits. Grid scoring compares the complete ordered integer list against the key. Both require a normal stop. Prose without additional matching numbers or identifiers is ignored. [vision.csv](results/vision.csv) contains extracted numbers, no model prose. The format code zh34 indicates the exact response 第三行,第四列. ordinal_pass adds a post-hoc check for Chinese row and column ordinals. The paired exact two-sided binomial calculation is descriptive. Shared prompts, layout families and block order limit inference.
- [runs.csv](results/runs.csv) records configuration, readiness, compilation counts and per-launch resource extrema. Allocation fields and memory samples are in MiB. Buffer and KV figures are the engine's reported memory-plan figures. Per-board peaks include the desktop. Process working set, private commit and summed WDDM dedicated/shared counters use the performance window including warmup. RAM and commit are system minima. Do not add independently sampled peaks or infer process VRAM from board totals.
- [energy.csv](results/energy.csv) integrates two NVML power readings at approximately 250 ms intervals by trapezoids between client request timestamps. It includes unrelated board use, excludes CPU, excludes inter-request gaps, and has no idle subtraction. No wall energy estimate. Summed decode speed divides total generated tokens by summed generation seconds.
- [tail.csv](results/tail.csv) retains the longest request's progress points at or beyond 102400. Elapsed time is inferred as position divided by logged cumulative rate. The slope of position against inferred time estimates late prefill. The first eligible chunk can straddle the threshold. Progress updates are sparse, rounded and exclude a partial final interval. This is a diagnostic estimate.
- [pilot.csv](results/pilot.csv) is a separate earlier series with matching prompts and different preceding workloads. It includes unusually slow starts. The two follow-up identifiers in this file refer to the earlier retrieval protocol. [handoff.csv](results/handoff.csv) and [events.csv](results/events.csv) are relative measurements from a separate scripted desktop integration. The custom application is outside this kit.

## Reading the code upstream

The [release notes](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.8.8), [gather configuration](https://github.com/RustingStudio/RustingStrata/blob/v1.8.8/src/cuda/mod.rs#L513-L564), [chunk condition](https://github.com/RustingStudio/RustingStrata/blob/v1.8.8/src/gpu_model/prefill.rs#L839-L853), [v1.8.7 numeric control](https://github.com/RustingStudio/RustingStrata/blob/v1.8.7/src/cuda/mod.rs#L507-L515) and [PLE path](https://github.com/RustingStudio/RustingStrata/blob/v1.8.8/src/gpu_model/prefill.rs#L145-L202) explain which changes each arm targets. The [earlier hardware conversation](https://github.com/RustingStudio/RustingStrata/issues/401) gave us the 80/20 comparison.
