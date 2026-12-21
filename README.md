# MiniMax H3 Safe SageAttention for ComfyUI

Guard against gray or noisy final frames in long MiniMax H3 renders on NVIDIA SM89 GPUs. This companion node works alongside KJNodes and affects only the workflows that use it.

[Quick start](#quick-start) · [Example workflow](examples/minimax_h3_1080_safe_workflow.json) · [Chinese guide](README.zh-CN.md) · [Join Discord](https://discord.gg/p4U8vnY5ET) · [Report an issue](https://github.com/liaowu-alex/ComfyUI-MiniMaxH3-SafeSageAttention/issues)

![In the recorded 362-frame render, the original run ended with 44 gray frames. The patched run had none in that interval.](./overview.svg)

## Quick start

Use an **SM89 GPU** (compute capability 8.9, such as an RTX 4090), Python 3.10 or later and a ComfyUI build with MiniMax H3 support. [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) must already load its MiniMax H3 memory-efficient attention node, long-sequence Q/K kernel, SageAttention and Triton.

From the ComfyUI directory, install the companion alongside your existing KJNodes checkout.

```bash
cd custom_nodes
git clone https://github.com/liaowu-alex/ComfyUI-MiniMaxH3-SafeSageAttention.git
```

Restart the ComfyUI process. The package adds no pip dependencies. Open a copy of your affected workflow and replace **MiniMax H3 Mem Eff Sage Attention Patch** with **MiniMax H3 Safe SageAttention Patch**.

```text
UNETLoader → PathchSageAttentionKJ → MiniMax H3 Safe SageAttention Patch → EasyCache
```

Keep the upstream `PathchSageAttentionKJ` node. Use **only one H3 patch** per `MODEL` chain. The [example workflow](examples/minimax_h3_1080_safe_workflow.json) contains just this chain. Select your own H3 checkpoint and connect the chain to your existing generation and export nodes.

## Settings and checks

The patch has one `MODEL` input, one `MODEL` output and no tuning controls. In a saved workflow, look for `LiaowuMiniMaxH3SafeSageAttentionPatch` to confirm the replacement.

| What you see | What to check |
| --- | --- |
| A log entry beginning with `Materialized MiniMax H3 V` | The node made a contiguous copy. The log reports its temporary memory cost once per shape and stride combination. |
| Missing KJNodes symbols or kernels | Check KJNodes, Triton and SageAttention in the environment running ComfyUI. Restart after changes. |
| An unsupported GPU error | Verify the GPU hosting the model has compute capability 8.9. Other architectures are outside this patch’s scope. |
| A padded V tensor error | The kernel cannot address the padded output. Reduce sequence length or resolution before retrying. |

## What changed in the test render

The project tested a 362-frame, 1088 × 1952 video at 24 fps on an RTX 4090 with 48 GiB, SageAttention 2.2.0 and unmodified KJNodes at `3f200542`. All 362 frames decoded in the patched run. The final 44 frames, gray in the original output, contained no gray frames in this run.

The temporary FP16 copy used about **3.08 GiB** in that case. Memory cost depends on tensor shape and dtype. After updating KJNodes, rerun a short baseline and the affected long clip, then inspect the ending. See the [full test configuration](README.zh-CN.md) and [changelog](CHANGELOG.md).

## How the guard works

SageAttention 2.2.0 uses 32-bit offsets in its fused FP8 value quantizer. In the recorded run, the strided value tensor reached an element offset of 4,966,484,991, above the unsigned 32-bit maximum of 4,294,967,295. A render could finish while reading the wrong rows.

The [implementation](safe_sageattention.py) checks shape and strides before quantization. It reuses compatible views, makes a contiguous copy after Q/K quantization when required, and stops if even the padded output exceeds the addressing limit.

Run the [tests](tests/) from the repository root with `python -m unittest discover -s tests -v`. The CPU tests use PyTorch meta tensors to check large shapes without allocating the full video tensors.

## License and credits

Licensed under [GPL-3.0](LICENSE). The attention scheduling adapts code from [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes). See [NOTICE](NOTICE) and [upstream PR #748](https://github.com/kijai/ComfyUI-KJNodes/pull/748).
