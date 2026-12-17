# llama.cpp-mach1

> [!WARNING]
> **This is a vibecoded fork.** The changes in this repository were written by AI coding agents under human direction and have not been audited or formally reviewed. Use at your own risk.

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that runs **Mach-1**, **Mach-2** and **Majorana-1** models.
Get the model from [SyzygyResearch/Mach-1-Additive-35B-GGUF](https://huggingface.co/SyzygyResearch/Mach-1-Additive-35B-GGUF), or see [Mach-2-Additive-Medium](#mach-2-additive-medium) and [Majorana-1](#majorana-1).

## Vulkan performance (this fork)

This fork adds a Vulkan decode path for [Majorana-1](#majorana-1) (Inkling-2-Mini at 1.716 bpw, 5.31 GiB GGUF). Measured on 2026-12-17 on a GeForce RTX 4060 8 GB (driver 620.70.06), Ryzen 5 5600, after merging upstream `140fb8e` (CUDA RTX 30/40 tuning) and `257c8b1` (CPU trellis speedup):

| Backend | tg128, `-r 1` (fresh process) | tg128, `-r 2` | pp128 |
|---|---:|---:|---:|
| CUDA (`build/bin`, upstream + RTX 30/40 tuning) | 68.94 t/s (68.90–68.97) | 68.82 t/s (68.79–68.85) | 554.5 t/s |
| Vulkan (`build-vk`, this fork) | **59.29 t/s** (59.19–59.36) | **58.4 t/s** (58.35–58.48) | 528.7 t/s |
| Vulkan, loop-control + MoE-sum fusions disabled | 58.50 t/s | — | — |
| Vulkan, all fork fusions disabled | — | 46.98 t/s | — |

Commands:

```sh
# decode: -p 1 -n 128 -> tg128
./build-vk/bin/llama-bench -m Majorana-1.gguf -ngl 99 -fa on -ub 128 -ctk q4_0 -ctv q4_0 -p 1 -n 128 -r 1
# prompt processing: -p 128 -n 16 -> pp128, tg16
./build-vk/bin/llama-bench -m Majorana-1.gguf -ngl 99 -fa on -ub 128 -ctk q4_0 -ctv q4_0 -p 128 -n 16 -r 2
```

- tg128: three fresh processes (`-r 1`: 59.36, 59.32, 59.19) and three `-r 2` runs (58.35, 58.37, 58.48, ±1.1 spread on the current host load). The second repetition drifts down ~0.6–0.9 t/s as the card warms; absolute tg128 drifts by ~0.3 t/s between runs with the GPU/CPU state. On the same state the two newest fusions are worth ~+0.8 t/s over the mix-only baseline (58.50 → 59.29; loop-control fusion ≈ +0.55, MoE weighted-sum ≈ +0.18). CUDA: two `-r 1` and two `-r 2` runs on the same state.
- The latest Vulkan step replaced the small-K (`k == 16`) `mat_sk` rel-bias kernel with a coalesced float4 A-tile load + shared-memory transpose (the 48 rel-bias matmuls/token went from ~8.2 µs fused to ~3.1 µs) and cut an O(n_nodes) source scan in the PAD+matmul+SUB plan matcher to a bounded window (it cost ~0.2 ms/token of graph-build CPU). Net +1.0–1.2 t/s on top of the merged baseline (58.1 → 59.3 t/s), bit-identical outputs (Vulkan vs CUDA KL is unchanged at mean 0.001512 / max 0.020368).
- CUDA gained +7.7% decode and +5% prompt processing from merging upstream `140fb8e` (SM80/86/87/89 Ampere-class trellis schedule; our RTX 4060 previously ran the generic fallback: 64.03 → 68.94 t/s, 527 → 555 t/s). CUDA logits match the previous build (mean KL 4e-6 on 1024 tokens), and Vulkan logits are unchanged by the merge (merged Vulkan vs the old CUDA build still mean KL 0.001512, max 0.0204).
- Upstream `140fb8e` also added its own generic Vulkan trellis implementation (separate `trellis_mm` / `trellis_rotate` / `trellis_get_rows` shaders). On the same RTX 4060 it measures 26.16 t/s (`-r 1` tg128) and 48.55 t/s pp128, versus 59.29 t/s and 528.7 t/s for this fork's Vulkan path (decode 2.3×, prefill 10.9× faster). The merge keeps this fork's Vulkan implementation and does not compile the upstream shaders.
- "loop-control + MoE-sum fusions disabled" sets `GGML_VK_DISABLE_LOOPCTRL=1 GGML_VK_DISABLE_WSUM=1`; the context-mix fusion stays enabled. "all fork fusions disabled" sets `GGML_VK_DISABLE_{SITU,CONV,L2FUSE,NORMDEC,CTRLFUSE,CNORM,CTMIX,MATSKFUSE,SIGMUL,TRELLIS_GRP,MATVEC,TANH_MUL,MIX,LOOPCTRL,WSUM}=1` but keeps the base Vulkan trellis kernels; that row is one `-r 2` run.
- Fork fusions: the inkling2 context-mix (`inkling_mix`), loop-controller (`inkling_ctrl`) and MoE weighted-sum (`inkling_wsum`) kernels. `inkling_mix` replaces the stacked rms_norm + concat + query matmul + softmax + output matmul of a context mix with one dispatch (118 of 120 mixes; two fall back because their output buffers overlap inputs). `inkling_ctrl` replaces `concat + rms_norm + 3 control matvecs + 2 tanh + 2 mul + sub + add` plus the message and mixed-input CONT copies with two dispatches (attention controls: 57 of 72; the remaining 15 attention controls and the 24 FFN controls are left un-fused where the planner's buffer-overlap checks fail). `inkling_wsum` replaces the per-expert `MUL` plus the 7-deep `ADD` chain of the MoE expert reduction with one kernel (34 of 48 layer visits; for the other 14 the root ADD buffer aliases the 8-float expert-weight tensor, which the kernel cannot read safely). Loop-control weights are read from the existing f16 weight cache; the weighted sum keeps a separate multiply + add so it is bit-exact against the un-fused path.
- Quality on a 1024-token sample (8 × 128-token chunks, `-c 128 -b 1`): PPL **5.779** for Vulkan default, **5.805** for CUDA (same for the pre-merge and merged CUDA builds), **5.791** for Vulkan with loop-control + weighted-sum disabled. On the single-chunk 63-token sample: PPL 4.1303 Vulkan default, 4.1343 Vulkan with loop-control + weighted-sum disabled, 4.1365 CUDA. Vulkan default vs CUDA on the 1024-token sample: mean KL 0.001512 (max 0.0204), mean Δp -0.001% ± 0.075%. Loop-control fusion alone vs the un-fused Vulkan baseline: mean KL 0.00014 (max 0.0023), 100% top-p agreement; the MoE weighted-sum fusion is bit-exact (mean KL 1e-6 once FMA contraction is disabled). The `rms_norm`/`add_rms_norm`, L2 clip, CTMIX, PAD→mat_sk and dynamic short-conv fusions are bit-exact vs the un-fused Vulkan baseline.
- Token time is still dominated by the trellis matmuls: in the per-node profile about 14.0 ms of 18.3 ms is trellis kernels (1467 enqueued nodes/token, down from 1820 before the loop-control and weighted-sum fusions; the profile total includes ~0.95 ms of timestamp overhead, bench wall is ~16.9 ms). The remaining gap to CUDA is mostly trellis kernel efficiency (MoE `gate_up`/`down` ≈ 7.7 ms, attention groups/output ≈ 4.3 ms) and the coarser graph-level fusions in `ggml/src/ggml-cuda/fusion.cu`.

## Quick start

Download a build from [Releases](https://github.com/SyzygyResearch/llama.cpp-mach1/releases) — pick the archive for your hardware (**NVIDIA → cuda, AMD/Intel → vulkan**), unpack it, and run from inside:

```sh
./llama-cli -hf SyzygyResearch/Mach-1-Additive-35B-GGUF
```

The archive carries the binaries and their libraries, and the model downloads on first run.

## Build from source

Pick the backend for your hardware:

```sh
git clone https://github.com/SyzygyResearch/llama.cpp-mach1
cd llama.cpp-mach1

# NVIDIA (requires the CUDA toolkit)
cmake -B build -DGGML_CUDA=ON
# AMD / Intel / Apple Silicon (requires the Vulkan SDK, incl. glslc)
cmake -B build -DGGML_VULKAN=ON

cmake --build build --config Release -j
```

## Run

```sh
# straight from Hugging Face
./build/bin/llama-cli -hf SyzygyResearch/Mach-1-Additive-35B-GGUF

# interactive chat with a local file
./build/bin/llama-cli -m Mach-1-Additive-35B.mach1.gguf

# single-turn / scripted use
./build/bin/llama-cli -m Mach-1-Additive-35B.mach1.gguf -st -p "your prompt"

# OpenAI-compatible server
./build/bin/llama-server -m Mach-1-Additive-35B.mach1.gguf
```

GPU offload is automatic in GPU builds (no `-ngl` flag needed).

### Windows x64 CPUs without AVX2

Keep the `ggml-cpu-*.dll` files next to `llama-server.exe` and `llama-cli.exe`.
The Windows builds select a compatible CPU backend at startup. If an older
archive fails to start on a CPU without AVX2, use a build that includes
`ggml-cpu-x64.dll`, or build from an x64 Native Tools Command Prompt with
the backend flag for your GPU.

```bat
cmake -B build -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON
cmake --build build --config Release -j
```

## Vision

The multimodal variant pairs the same language GGUF with a projector file — get both from [SyzygyResearch/Mach-1-Additive-35B-Multimodal-GGUF](https://huggingface.co/SyzygyResearch/Mach-1-Additive-35B-Multimodal-GGUF):

```sh
./build/bin/llama-mtmd-cli \
  -m Mach-1-Additive-35B.mach1.gguf \
  --mmproj mmproj-Mach-1-Additive-35B-f16.gguf \
  --image photo.jpg -p "Describe this image."
```

`llama-server` takes the same `--mmproj` flag and accepts images through the OpenAI-compatible `image_url` content part.

## Mach-2-Additive-Medium

[SyzygyResearch/Mach-2-Additive-Medium-GGUF](https://huggingface.co/SyzygyResearch/Mach-2-Additive-Medium-GGUF) is Qwen3.8-Flash-Next at 1.7 bits per weight: one 130 GB file holding 26.7 GB of weights and the model's 102 GB n-gram embedding table. Build with CUDA, then:

```sh
# interactive chat
./build/bin/llama-cli -hf SyzygyResearch/Mach-2-Additive-Medium-GGUF -ngl 99 -fa on --mlock \
  --temp 1.0 --top-p 0.95 --top-k 20

# OpenAI-compatible server
./build/bin/llama-server -hf SyzygyResearch/Mach-2-Additive-Medium-GGUF -ngl 99 -fa on --mlock -c 32768 --jinja \
  --temp 1.0 --top-p 0.95 --top-k 20
```

- The weights go to the GPU, so it needs 32 GB of VRAM or more.
- The n-gram table stays in host RAM and is read a few rows per token, so the machine needs about 105 GB of free RAM.
- `--mlock` keeps the table resident. Without it the table is memory-mapped, and pages the OS drops are read back from disk during generation. Locking needs `ulimit -l unlimited` (or root).
- Sample at temperature 1.0, top_p 0.95, top_k 20, or the model can loop.
- The fast decode path is CUDA. AMD builds with HIP run the codec ops on the CPU.

## Majorana-1

[SyzygyResearch/Majorana-1-GGUF](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF) is Inkling-2-Mini at 1.716 bits per weight: one 5.71 GB file. Build with CUDA or Vulkan, or use the default Metal backend on a Mac.

```sh
# interactive chat
./build/bin/llama-cli -hf SyzygyResearch/Majorana-1-GGUF -ngl 99 -fa on -c 32768 --temp 1.0

# OpenAI-compatible server
./build/bin/llama-server -hf SyzygyResearch/Majorana-1-GGUF -ngl 99 -fa on -c 32768 --jinja --temp 1.0
```

- For NVIDIA GPUs, see the [Majorana-1 CUDA build and benchmarks](docs/majorana-cuda.md). Metal supports Apple silicon.
- Vulkan decodes the packed weights on the GPU. This fork carries its own Vulkan trellis path (see [Vulkan performance](#vulkan-performance-this-fork)), which is much faster than the generic Vulkan support added upstream in 140fb8e (measured 59.3 vs 26.2 t/s decode and 529 vs 49 t/s prompt processing on the same RTX 4060).
- On an 8 GB card, start with `-c 4096 -fa auto`. Check `llama-server --list-devices` and the model buffer sizes in the startup log. Large expert tensors can use two storage buffer ranges. Tensors that exceed the device limits fall back to the CPU.
- Speculative decoding works with Inkling-2-Mini's DSpark drafter: export it as in [docs/speculative.md](docs/speculative.md#dspark-draft-dspark), then add `-md Inkling-2-Mini-DSpark.gguf --spec-type draft-dspark --spec-draft-n-max 3`.
- Sample at temperature 1.0. The chat template is stored in the GGUF.

## Multi-GPU placement

Use `-sm layer` to split packed models across GPUs. For example, `-ts 3,1`
assigns about three quarters of the offloaded layers to the first device.
Omit `-ts` to split by available device memory. Check each device's
`model buffer size` at startup. Layers can have different sizes.

The CLI and server warn and use layer splitting if you request `-sm tensor`
with Mach-1, Mach-2 or Majorana-1. They keep your `-ts` proportions. With
the library or `llama-bench`, select layer splitting explicitly.

For a fully offloaded Majorana-1 model, the split counts 24 distinct layers
and the output. Each pass keeps its own KV cache on the device holding the
layer's weights. The weights stay packed. Each device that runs
packed projections loads one 2,544-byte lookup table.
Partial offload still counts logical layers for `-ngl`.

## Notes

- Mach-1, Mach-2 and Majorana-1 checkpoints need these builds — stock llama.cpp cannot load them, and `llama-quantize` refuses them by design (the weights are already packed code streams).
- Codec details and the backend support matrix are in [docs/mach1.md](docs/mach1.md).
- Everything else works as in [upstream llama.cpp](https://github.com/ggml-org/llama.cpp); see its README for the full tool and server documentation.

## License

MIT, same as upstream llama.cpp.
