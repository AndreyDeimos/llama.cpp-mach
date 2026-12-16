# llama.cpp-mach1

> [!WARNING]
> **This is a vibecoded fork.** The changes in this repository were written by AI coding agents under human direction and have not been audited or formally reviewed. Use at your own risk.

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that runs **Mach-1**, **Mach-2** and **Majorana-1** models.
Get the model from [SyzygyResearch/Mach-1-Additive-35B-GGUF](https://huggingface.co/SyzygyResearch/Mach-1-Additive-35B-GGUF), or see [Mach-2-Additive-Medium](#mach-2-additive-medium) and [Majorana-1](#majorana-1).

## Vulkan performance (this fork)

This fork adds a Vulkan decode path for [Majorana-1](#majorana-1) (Inkling-2-Mini at 1.716 bpw, 5.31 GiB GGUF). Measured on 2026-12-16 on a GeForce RTX 4060 8 GB (driver 620.70.06), Ryzen 5 5600:

| Backend | tg128, `-r 1` (fresh process) | tg128, `-r 2` | pp128 |
|---|---:|---:|---:|
| CUDA (`build/bin`, upstream fast path) | 63.95 t/s | 64.03 t/s | 528.0 t/s |
| Vulkan (`build-vk`, this fork) | **56.10 t/s** (55.96–56.39) | **55.40 t/s** (55.25–55.65) | 528.4 t/s |
| Vulkan, all fork fusions disabled | — | 46.52 t/s | 505.0 t/s |

Commands:

```sh
# decode: -p 1 -n 128 -> tg128
./build-vk/bin/llama-bench -m Majorana-1.gguf -ngl 99 -fa on -ub 128 -ctk q4_0 -ctv q4_0 -p 1 -n 128 -r 1
# prompt processing: -p 128 -n 16 -> pp128, tg16
./build-vk/bin/llama-bench -m Majorana-1.gguf -ngl 99 -fa on -ub 128 -ctk q4_0 -ctv q4_0 -p 128 -n 16 -r 2
```

- tg128: mean of nine fresh processes (`-r 1`) and five `-r 2` runs on the current build. The second repetition drifts down ~0.7 t/s as the card warms, so the fresh `-r 1` range (55.96–56.39) is the steady-state decode rate. Absolute tg128 drifts by ~0.3 t/s between runs with the GPU/CPU state; on the same state the A/B gain over the previous build is ~+0.35 t/s (55.6 → 56.0). CUDA: one `-r 1` run on the current state and three earlier `-r 2` runs (64.01–64.04).
- "all fork fusions disabled" disables the Vulkan fusion plans (`GGML_VK_DISABLE_{SITU,CONV,L2FUSE,NORMDEC,CTRLFUSE,CNORM,CTMIX,MATSKFUSE,SIGMUL,TRELLIS_GRP,MATVEC,TANH_MUL}`) but keeps the base Vulkan trellis kernels; its numbers are from one `-r 2` run and one `-p 128 -n 16 -r 1` run.
- Quality on a 1024-token sample (8 × 128-token chunks): PPL **4.6648 ± 0.40** for Vulkan default, **4.6502 ± 0.40** for CUDA, **4.6811 ± 0.41** for Vulkan with all fork fusions disabled. On a 63-token sample, Vulkan default vs CUDA: KL 0.00007, ΔP RMS 0.23%, 62/63 top-1 agreement (one near-tie flip). The `rms_norm`/`add_rms_norm`, L2 clip, CTMIX, PAD→mat_sk and dynamic short-conv fusions are bit-exact vs the un-fused Vulkan baseline (logits identical on the 63-token sample, PPL 4.1297).
- About 72% of the Vulkan token time is the trellis matmuls (12.8 ms of 17.7 ms, 2328 nodes/token; the per-token GPU profile total is down from 18.1 ms / 2535 nodes before the PAD and dynamic short-conv fusions); the remaining gap to CUDA is mostly trellis kernel efficiency and the coarser graph-level fusions in `ggml/src/ggml-cuda/fusion.cu`.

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

[SyzygyResearch/Majorana-1-GGUF](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF) is Inkling-2-Mini at 1.716 bits per weight: one 5.71 GB file. Build with CUDA (or on a Mac, where Metal is the default), then:

```sh
# interactive chat
./build/bin/llama-cli -hf SyzygyResearch/Majorana-1-GGUF -ngl 99 -fa on -c 32768 --temp 1.0

# OpenAI-compatible server
./build/bin/llama-server -hf SyzygyResearch/Majorana-1-GGUF -ngl 99 -fa on -c 32768 --jinja --temp 1.0
```

- The upstream fast decode paths are CUDA, tuned for Ampere, Hopper and Blackwell, and Metal on Apple silicon. This fork adds a Vulkan decode path for Majorana-1 (see [Vulkan performance](#vulkan-performance-this-fork)); CUDA remains the faster path.
- Speculative decoding works with Inkling-2-Mini's DSpark drafter: export it as in [docs/speculative.md](docs/speculative.md#dspark-draft-dspark), then add `-md Inkling-2-Mini-DSpark.gguf --spec-type draft-dspark --spec-draft-n-max 3`.
- Sample at temperature 1.0. The chat template is stored in the GGUF.

## Notes

- Mach-1, Mach-2 and Majorana-1 checkpoints need these builds — stock llama.cpp cannot load them, and `llama-quantize` refuses them by design (the weights are already packed code streams).
- Codec details and the backend support matrix are in [docs/mach1.md](docs/mach1.md).
- Everything else works as in [upstream llama.cpp](https://github.com/ggml-org/llama.cpp); see its README for the full tool and server documentation.

## License

MIT, same as upstream llama.cpp.
