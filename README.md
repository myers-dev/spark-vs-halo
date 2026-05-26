![DGX Spark and AMD Ryzen AI Halo side by side](spark-vs-halo-logo.jpeg)

# One Box or Many? DGX Spark vs AMD AI Halo for Agentic Workloads

![DGX Spark and AMD Ryzen AI Halo side by side](spark-vs-halo.jpeg)

Most of what I do with my DGX Sparks is multi-node work. I have run a single model split across two nodes with tensor parallelism, tested disaggregated serving where prefill and decode run on separate boxes (see [How to Run NVIDIA Dynamo Disaggregated](https://andrewmyersai.substack.com/p/how-to-run-nvidia-dynamo-disaggregated)), measured what really happens across the link during inference (see [What Actually Happens When You Run Disaggregated Inference on Two DGX Sparks](https://andrewmyersai.substack.com/p/what-actually-happens-when-you-run)), and benchmarked three models across two nodes (see [Testing Three Models on Two Sparks](https://www.linkedin.com/pulse/testing-three-models-two-sparks-andrew-myers-dzige/)). The interesting part for me is never the single box. It is the fabric between boxes.

So when people compare it to AMD's [Ryzen AI Halo platform](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html) built on the Ryzen AI Max+ 395 (codename "Strix Halo"), my first question is not "which chip is faster." It is the architectural one: for serving LLMs and agents, is a cluster of small unified-memory boxes tied together with an RDMA fabric the right design at all? And if it is, can the AI Halo even participate?

I have not run the AI Halo myself yet. I am looking to try it if I get a chance, because playing with a different accelerator is interesting on its own. Everything below is from public specifications and reviews, cross-checked where possible, with the gaps called out. Spec sheets for reference: the [NVIDIA DGX Spark datasheet](https://www.aspsys.com/wp-content/uploads/2025/05/nvidia-dgx-spark-datasheet.pdf) and the [AMD Ryzen AI Max+ 395 product page](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html). For the GPU side I cross-checked TechPowerUp's entries for the [NVIDIA GB10](https://www.techpowerup.com/gpu-specs/gb10.c4342) and the [Radeon 8060S](https://www.techpowerup.com/gpu-specs/radeon-8060s.c4270), since the AI Halo (per the AMD spec page) uses the Radeon 8060S as its integrated GPU.

## The Short Version

The two machines are more alike than different. Both are compact, single-box, 128GB unified-memory systems. Both run the same models from Hugging Face through the same serving stack. There is no drastic architectural break between them: it is the same concept of parallel computing over a shared memory pool, with NVIDIA adding a coherent CPU-GPU link and AMD adding an NPU. For single-node inference, the hardware is becoming irrelevant.

Where they split is multi-node. The Spark was built to be one node in a cluster. The AI Halo was built to be a single box, and there is no straightforward way to do multi-node inference on it. The Spark wins today, but mostly on networking and software maturity, not on a fundamental architectural advantage.

## For Single-Node Inference, Does the Hardware Even Matter?

Start with what most people actually do: run one model on one box. For single-node inference, the hardware matters less than the spec gap suggests.

Almost every model anyone runs locally comes from Hugging Face. I believe the download step should be identical on both machines: `hf download Qwen/Qwen3-4B` pulls the exact same weights whether the box has a Blackwell GPU or a Radeon iGPU. The model does not know or care what hardware it runs on. That layer is already fully hardware-neutral.

If good abstractions hold all the way down, the hardware underneath stops mattering, the same way it does in normal software. A person using Gmail and Google Docs does not care whether they are on Windows, Mac, or Linux, because the browser abstracts the OS away. The same logic applies here: you pull a model from Hugging Face, you run `vllm serve`, you get an OpenAI-compatible endpoint. At that point Blackwell versus RDNA, CUDA versus ROCm, is an implementation detail you never see.

vLLM is the key layer. It is the common serving interface both platforms target, and it exposes the same API regardless of the backend. When `vllm serve` behaves the same on the Spark and the AI Halo, the hardware really does disappear behind it.

vLLM is supported on the AI Halo. AMD lists it as a supported framework on the Ryzen AI Halo developer platform with its validated ROCm stack ([reference](https://www.amd.com/en/blogs/2026/amd-powers-next-generation-agent-computers-with-new-ryzen-ai-hal.html)). So the same model from Hugging Face and the same `vllm serve` command give you the same OpenAI-compatible endpoint on either machine.

What made CUDA dominant was never the chip itself. It was that the whole software stack just works without fighting it. For single-node inference, AMD has now reached that point on its own platform: pull the model, run vLLM, get an endpoint, with the hardware underneath invisible. That is the proof that for single-box use, the architecture no longer decides the outcome.

## Why Bother With Multi-Node At All?

If a single AI Halo fits a 70B model in its 128GB and runs it, a fair question is: why would anyone reach for a second box? For me there is one reason: when the model is too big for a single box. 128GB fits a quantized 70B comfortably and a heavily quantized larger model barely. Pool two or three nodes and you can hold models that simply do not fit in one, up to the 405B class NVIDIA advertises for two linked Sparks.

The other multi-node techniques (speculative decoding across nodes, disaggregated prefill and decode in the [Dynamo pattern](https://andrewmyersai.substack.com/p/how-to-run-nvidia-dynamo-disaggregated), cross-node KV-cache transfer) are interesting to build and worth understanding, but in my own testing they did not give me a large practical advantage over a single node. So the clean justification for clustering is model size. If your models fit in one box, a single machine is enough, and the AI Halo is a fine, cheaper choice. If they do not, the next section is the problem.

## Can You Cluster AI Halos?

A single AI Halo runs a model on its one iGPU and 128GB pool with a plain `vllm serve <model>`. No tensor parallelism, no networking, nothing to configure. It fits and runs models up to roughly 70-100B quantized on its own. The AI Halo's whole pitch is to make you not need a second box.

What it does not have is a conventional multi-node path. With a single 10GbE port and no RDMA fabric, there is no built-in way to link two AI Halos for tensor parallelism the way you link two Sparks. Whether it can be made to work some other way is an open question I have not tested, but out of the box, multi-node is not there.

Contrast with the Spark, where this is native. The [ConnectX-7 with dual QSFP 200GbE, RoCE, and GPUDirect RDMA is built in](https://www.tomshardware.com/pc-components/gpus/nvidia-dgx-spark-review). You plug two together and tensor parallelism works, with tuning. Multi-node is a designed-in, first-class feature. That is the difference between a machine built to scale out and a machine built to be a single box.


## Specs at a Glance

| Component | NVIDIA DGX Spark (GB10) | AMD Ryzen AI Halo (Ryzen AI Max+ 395) | Comment |
|---|---|---|---|
| SoC | GB10 Grace Blackwell Superchip | Ryzen AI Max+ 395 "Strix Halo" APU | The SoC is the whole system (CPU, GPU, memory controller, IO) on one package. Different approaches: NVIDIA connects a discrete-class GPU to an Arm CPU, AMD puts CPU, iGPU, and NPU into one APU. |
| CPU | 20-core Grace Arm (10x Cortex-X925 + 10x Cortex-A725) | 16-core / 32-thread Zen 5, up to 5.1 GHz | A tradeoff, not a clear winner. CPU mostly does orchestration and is rarely the bottleneck. AMD's x86 runs everything natively; NVIDIA's Arm needs aarch64 builds. |
| GPU | Blackwell, 6144 CUDA cores, 5th-gen Tensor Cores | Radeon 8060S iGPU, 40 RDNA 3.5 CUs (gfx1151) | NVIDIA is better on raw capability and software. CUDA, FP4, and a mature stack are ahead of RDNA 3.5 on ROCm for now. |
| NPU | None (work runs on GPU) | XDNA 2, 50 TOPS | A dedicated low-power AI accelerator. AMD targets it at steady-state agent work (parsing prompts, planning), not raw token throughput. |
| Peak AI compute | ~1 PFLOP FP4 (sparse) | iGPU + 50 TOPS NPU | No comparable FP4 figure is published for the AI Halo, so this is not a direct comparison. |
| Memory | 128GB LPDDR5x unified, 273 GB/s | 128GB LPDDR5x-8000 unified, 256 GB/s (256-bit) | Almost the same, Spark is a little higher. Neither uses HBM, both are LPDDR5x unified. |
| Internal interconnect | NVLink-C2C (coherent CPU-GPU) | On-package fabric (monolithic-style APU) | NVLink-C2C is coherent, so CPU and GPU share memory with no copies. The APU is coherent on-package. Spark's interconnect is the more notable engineered part. |
| Backbone networking | ConnectX-7, dual QSFP 200GbE, RoCE/RDMA, GPUDirect | 1x 10 GbE, no RDMA fabric | Spark is much better here, and it is the decisive difference. The ConnectX-7 fabric is the reason the Spark can work as a cluster node. The AI Halo has no equivalent. |
| Host networking | 10 GbE RJ45, Wi-Fi 7 | Wi-Fi 7, Bluetooth 5.4, 3x USB-C / USB4 | Spark is better on the wired link. Both cover client and edge connectivity. |
| Software stack | DGX OS (Ubuntu 24.04), CUDA, NCCL, TensorRT | ROCm, Linux or Windows | NVIDIA's stack is mature and production-ready. ROCm on Strix Halo works and vLLM is supported on AMD's platform. |
| TDP | 240W system / 140W SoC | 120W (configurable 45-120W) | Halo is better. Half the power, configurable down to 45W. |
| Price | $3,999 (NVIDIA) | ~$2,000-2,500 for 128GB systems | Halo is cheaper. |

### GPU vs GPU: Blackwell against Radeon 8060S

| GPU metric | GB10 Blackwell (Spark) | Radeon 8060S (AI Halo) |
|---|---|---|
| Architecture | Blackwell (GB20B) | RDNA 3.5 (Strix Halo) |
| Release | October 2025 | January 6, 2025 |
| Process | TSMC 3nm-class | TSMC 4nm |
| Shading units / CUDA cores | 6144 | 2560 |
| SMs / Compute Units | 48 SMs | 40 CUs |
| Tensor cores | 384 (5th-gen) | none (uses CU matrix paths) |
| RT cores | 48 | 40 |
| Base clock | 1665 MHz | 1295 MHz |
| Boost clock | 2418 MHz | 2900 MHz |
| FP32 (dense) | ~31 TFLOPS | 14.85 TFLOPS |
| Headline AI figure | ~1 PFLOP sparse FP4 | part of 126 TOPS combined (iGPU + NPU) |

## Memory: LPDDR5x vs LPDDR5x (Not HBM)

| Metric | DGX Spark | AMD AI Halo |
|---|---|---|
| Type | LPDDR5x unified | LPDDR5x-8000 unified |
| Capacity | 128GB | Up to 128GB |
| Nominal bandwidth | 273 GB/s | 256 GB/s (256-bit bus) |
| Convertible to VRAM | Fully unified/coherent | Up to 96GB via Variable Graphics Memory |

## CPU

| | DGX Spark | AMD AI Halo |
|---|---|---|
| ISA | Arm (aarch64) | x86-64 |
| Config | 20 cores (10x Cortex-X925 + 10x Cortex-A725) | 16 cores / 32 threads, Zen 5 |
| Clock | Mixed big.LITTLE | Up to 5.1 GHz |
| Cache | Grace Arm complex | 64MB L3 (80MB total) |

## Supported Software

The NVIDIA side is the safe default. CUDA is what most AI software is written and tested against first, so almost everything works out of the box, and NCCL/TensorRT are what I rely on for multi-node and optimized inference. The cost is lock-in and a fixed OS.

## Published Performance Numbers

I have not benchmarked the AI Halo myself, so these are published numbers from other people, using different backends and quantizations. Treat them as rough ranges. Decode (token generation) is what matters for chat-style use, and both machines are memory-bandwidth-bound there.

| Workload | DGX Spark (decode t/s) | AMD AI Halo (decode t/s) |
|---|---|---|
| Llama 3.1 8B (small dense) | ~38 t/s (NVFP4, TRT-LLM); high under batching | ~40-48 t/s (iGPU) |
| GPT-OSS 20B (MoE) | ~82 t/s (MXFP4, llama.cpp) | not directly comparable |
| GPT-OSS 120B (MoE) | ~55 t/s (single node, MXFP4) | runs (fits in 128GB), slower |
| Llama 3.3 70B (large dense) | ~2.9 t/s (my own Two Sparks test) | ~5 t/s |
| Phi-3.5 (small, MLPerf) | not published in same test | up to 61 t/s (AMD MLPerf, NPU+iGPU) |

## Bottom Line

The verdict is not "NVIDIA crushes AMD." The two machines are conceptually the same: a shared 128GB LPDDR5x pool, a GPU reading it, a CPU alongside. Same parallel-computing idea, no drastic architectural break, similar memory bandwidth, similar single-stream decode. AMD adds an NPU I do not yet have a use for. NVIDIA adds a coherent CPU-GPU link and, crucially, a real network fabric. For single-node inference, the hardware is becoming irrelevant, and Hugging Face plus vLLM are the proof: pull the same model, run the same command, get the same endpoint.

So if your work stops at one box, the AI Halo is a fine, cheaper choice, and so is an Apple Mac Studio, which AMD names as a direct competitor in the same unified-memory niche. All three (Spark, AI Halo, Mac Studio) pull models from Hugging Face and serve them locally; at single-box scale the hardware does not matter much. My advice here is the old engineering rule: if something is working, do not touch it. If you already run local inference happily on one machine, there is no reason to switch. The case for trying the AI Halo specifically is different: you would do it because you want to grow the AMD ecosystem, support a real alternative to NVIDIA, and have a cheaper x86 box, not because single-node inference demands it.

The reason I still pick the Spark today is the one thing that does not abstract away: multi-node. My work needs models too big for a single box, sharded across a fabric. The Spark does that natively with ConnectX-7. The AI Halo, with one 10GbE port and no RDMA fabric, has no conventional multi-node path. That is the difference between a scale-out node and a scale-up workstation.

## References

- AMD: [Ryzen AI Halo developer platform announcement](https://www.amd.com/en/blogs/2026/amd-powers-next-generation-agent-computers-with-new-ryzen-ai-hal.html) (vLLM, PyTorch, llama.cpp, ROCm support)
- AMD: [Ryzen AI Halo for AI developers](https://www.amd.com/en/products/processors/consumer/ryzen-ai/ryzen-ai-halo.html) (full ROCm, day-0 model support)
- ROCm docs: [Strix Halo system optimization](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/index.html)
- Phoronix: [Strix Halo performance with ROCm 7.0](https://www.phoronix.com/review/amd-rocm-7-strix-halo) (vLLM and llama.cpp tested)
- epheo: [Running vLLM on Strix Halo](https://blog.epheo.eu/notes/strix-halo/index.html) (building against ROCm nightly, current rough edges)
- TinyComputers: [Running vLLM in Docker with ROCm](https://tinycomputers.io/posts/running-vllm-in-docker-with-amd-rocm-and-the-continuedev-cli.html) (the smoother Docker path)
- TechPowerUp: [NVIDIA GB10](https://www.techpowerup.com/gpu-specs/gb10.c4342), [Radeon 8060S](https://www.techpowerup.com/gpu-specs/radeon-8060s.c4270)


