# Memory optimizations

This project uses several techniques to minimize GPU memory usage. All of them are flags
of `TrainingConfig` ([`algorithms/base.py`](../algorithms/base.py)) that are forwarded to
the TRL trainer configs. Their effect was **not** measured in this repo (no on/off ablation
has been run); the figures quoted below are the cited authors' own. Back to the [README](../README.md).

## Liger Kernel

```python
use_liger_kernel=True
```

[Liger Kernel](https://github.com/linkedin/Liger-Kernel) provides memory-efficient Triton
kernels for LLM training operations (fused RMSNorm, RoPE, SwiGLU, cross-entropy, fused
linear cross-entropy). Its README reports that it can raise multi-GPU training throughput by
20% and cut memory usage by 60%; its own LLaMA 3-8B example quotes ~20% faster training with
over 40% memory reduction (4×A100, FSDP). See also the paper
[Hsu et al., 2024, arXiv:2410.10989](https://arxiv.org/abs/2410.10989).

## Gradient checkpointing

```python
gradient_checkpointing=True
```

Trades compute for memory by recomputing activations during the backward pass instead of
storing them ([Chen et al., 2016, arXiv:1604.06174](https://arxiv.org/abs/1604.06174);
[transformers guide](https://huggingface.co/docs/transformers/perf_train_gpu_one)).

## BF16 precision

```python
bf16=True
```

Uses bfloat16 mixed precision for reduced memory and faster training
([transformers guide](https://huggingface.co/docs/transformers/perf_train_gpu_one)).

## What the logs show

The production logs print GPU memory every step. Peak **allocated** memory stays below the
card's VRAM, but memory **reserved** by PyTorch's caching allocator exceeds it (exact values
are regenerated into the README's *Hardware* block from the logs). So the 0.5B runs did not
stay within physical VRAM, and "runs on a 6 GB GPU" (an earlier README claim) is unverified.
