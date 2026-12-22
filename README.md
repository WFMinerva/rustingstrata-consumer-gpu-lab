# Running a 35B desktop assistant on two 8 GB GPUs — 128K prefill, expert placement and a one-slot cache trap

[中文报告](README.zh-CN.md) · [Reproduction and hashes](METHODS.md) · [Offline explorer](index.html) · [Request data](results/requests.csv)

Download and extract the folder before opening index.html. Use Python 3.12 to run `python test_public.py` and `python summarize.py` offline. The MIT license covers original code, synthetic fixtures and documentation in this kit only. Supply your own engine, model and projector.

Thanks for the suggestions in [#401](https://github.com/RustingStudio/RustingStrata/issues/401), especially the idea of trying 80/20 on the RTX 4060 Ti and RTX 2070. I came back with a stopwatch, two board power readings, and a question I hadn't thought to ask last time. What happens when the desktop client quietly sends a short request between two long ones?

On this machine, switching on QSA gather saved about three seconds at two long prompt lengths. Scheduling a title-like request at the wrong time cost over twenty seconds on a much shorter conversation. Both effects matter when you are waiting at the keyboard.

## What we actually run

The previous daily engine was 1.8.5. We evaluated 1.8.7 and moved the desktop assistant to 1.8.8. It runs on Windows 11 with 32 GiB RAM, an i5-14600KF, an RTX 4060 Ti 8 GB driving the display and an RTX 2070 8 GB, in that CUDA order. The driver was 621.47.

Our usual checkpoint is Qwen4-35B-A3B-Heretic IQ4_XS with its BF16 projector. We also tried the Unsloth UD-IQ4_XS quantization of the original model on a text-only subset. Most tests used 131,072 context, one slot, 75/25 split, q8 K and q4 V, 1,792-token chunks, four threads, MTP 1, CUDA spin and `--cache-ram 0`. We forced temperature 1, top-p 0.95, top-k 20, min-p 0, seed 42 and low reasoning.

We used EvalScope perf 1.15.0, streaming one request at a time. Each launch got a short warm-up outside the reported request times. First chunk is a client measurement and can arrive before a visible answer. Across 35 completed launches there were 368 measured requests plus 35 warm-ups. All materials were synthetic.

## The useful part of the QSA curve

![curve](figures/curve.svg)


I initially thought this was a roughly 5% improvement near 128K. That estimate came from one default run and two auto runs. The longer series changed my mind.

We compared an unset `STRATA_CUDA_QSA_GATHER` with `auto` on the same 1.8.8 binary. Each launch read seven fictional inventories, in increasing order, retrieving three identifiers from specified rows. Headers varied and the server reported zero cached tokens. Both arms got 28/28 right.

| Prompt tokens | Unset mean, s | Auto mean, s | Paired median saving, s | Auto faster |
|---:|---:|---:|---:|---:|
| 32,674 | 22.34 | 34.26 | −0.60 | 1/4 |
| 65,543 | 43.83 | 46.84 | −0.51 | 1/4 |
| 98,150 | 70.26 | 69.08 | +0.34 | 2/4 |
| 106,433 | 75.35 | 75.77 | −1.00 | 1/4 |
| 114,715 | 83.63 | 80.37 | +2.73 | 4/4 |
| 122,737 | 89.61 | 86.41 | +3.47 | 4/4 |
| 126,878 | 93.55 | 92.70 | +2.50 | 3/4 |

The order was unset/auto, auto/unset, unset/auto, auto/unset. After two pairs we had less host headroom. We limited the server working set to 11,776 MiB and the client's numerical libraries to one thread for both sides of subsequent pairs. The third auto launch took 69.83 s at 32,674 and 101.71 s at 126,878. We kept it and added the fourth pair in reverse order. At the longest point the four savings were +3.55, +7.14, −8.74 and +1.45 seconds. Averages alone hide that reversal.

The [auto heuristic](https://github.com/RustingStudio/RustingStrata/blob/v1.8.8/src/cuda/mod.rs#L513-L564) gave 2,048 × 50 = 102,400 here. The [chunk check](https://github.com/RustingStudio/RustingStrata/blob/v1.8.8/src/gpu_model/prefill.rs#L839-L853) helps explain why crossing that position by a little buys so little. A fit to progress updates above it on the longest request gave roughly 1,086–1,179 tok/s unset and 1,374–1,446 auto. Those are slopes inferred from rounded cumulative rates. They exclude the final unreported interval and cannot identify kernel time. The slow short run was below the threshold. We have no evidence that gather caused that slowdown.

For context, 1.8.5 took 94.00 s once at the longest point. An earlier 1.8.7 pilot took 94.56 s unset and 90.97 s with a numeric 102400 threshold. The convenience in 1.8.8 is the opt-in heuristic. Our Unsloth pair went from 98.33 to 93.55 s. With turbo4 for both K and V on the Heretic checkpoint the pair went from 151.46 to 129.47 s. Each secondary arm got all three lookups right. One turbo4 launch was interrupted by an application update and repeated in full. Compilation was outside request timing.

## Where the PLE memory goes

At MTP 1 in the earlier pilot, `STRATA_PLE_TILE=1024` reduced the reported prefill buffer from 545 to 443 MiB on each card. The primary GPU gained 66 resident experts, from 2,286 to 2,352. The second already held all 2,816. Looking only at total board usage can obscure that change.

We repeated with `--fixed-experts`, MTP 0 and temperature 0, in off/on/on/off order. Primary residency still changed from 2,328 to 2,388. The second held 2,560 throughout. All six writing prompts exhausted their 512-token budget in reasoning. Reasoning fingerprints matched within each setting and differed across settings on all six. There was no visible prose to compare. Three additional retrieval prompts produced identical visible and reasoning fingerprints across all four launches and all twelve answers were correct.

Trying an explicit 1,280/512 MiB VRAM margin to equalize placement failed on five requests. The guard refused a 4 MiB allocation with 607 MiB free. We stopped that experiment. We cannot isolate arithmetic differences from placement, or infer a writing quality change.

## Back to the split question

![split](figures/split.svg)


The 80/20 suggestion paid off during decode. For these three long prompts, prefill dominated the wait.

| Split | Sum of first chunks | Decode tok/s | Two-board Wh | Correct |
|---|---:|---:|---:|---:|
| 80/20 | 212.92 s | 71.58 | 11.01 | 2/3 |
| 75/25 | 199.97 s | 64.23 | 10.92 | 3/3 |
| 85/15 | 226.56 s | 64.73 | 11.37 | 3/3 |
| 92/8 | 256.79 s | 63.68 | 12.18 | 3/3 |

One launch each, with different output lengths. NVML samples cover both boards during the requests, including desktop activity. CPU energy is excluded. The 0.09 Wh gap is too small to call a win. At 80/20 the middle identifier came from the preceding row on the 106,433-token task. A single miss cannot establish a split-dependent correctness problem.

## What the assistant taught us

![handoff](figures/handoff.svg)


With one slot and zero host cache, we replayed nine turns over a 32K inventory. On three follow-ups the server reused 32,678, 32,768 and 32,859 tokens. In a second launch we inserted unrelated title-like requests immediately before those same turns. Reuse dropped to zero every time. Median first chunk went from 0.33 to 22.80 seconds. We scripted canonical history to keep the prompts identical. This isolates request ordering. We did not capture a particular client's network traffic.

In a separate scripted desktop run, the title used a 2,273-token excerpt before the 27,948-token main request. The follow-up reused 28,030 of 28,072 tokens. For image generation the application unloads the language model, waits for memory, runs ComfyUI and restores the conversation. We saw two successful handoffs. A scarf turned gold while its reflection stayed red. Resource recovery and edit fidelity need separate checks.


![vision](figures/vision.svg)

Finally, we paired 112 generated grids across 1.8.7 and 1.8.8. Each scored 54/56 on locating a square and 56/56 on reading a specified cell. Four results disagreed. One 1.8.8 response said “第三行,第四列” (row three, column four), which was correct but missed the digits-only scorer. Accepting Chinese ordinals post hoc gives 111/112 versus 110/112. Median request time went from 3.33 to 3.64 s. I wouldn't claim a general vision gain from these grids.

## Questions for maintainers

1. Would a chunk counter for the gather path help users tell whether a prompt ran enough eligible chunks to benefit?
2. Is there a supported way to pin the same expert count and placement across PLE settings while keeping the allocation guard active?
3. Would you find a calibration example useful that separates prefill-heavy and decode-heavy workloads and reports the two board budgets independently?

We kept 75/25 for long documents, enabled auto for the assistant process and left PLE tiling unset. I'd especially welcome a repeat on a different pair of cards, including the slow runs.

Uses RustingStrata by Vasyl Trefilov.
