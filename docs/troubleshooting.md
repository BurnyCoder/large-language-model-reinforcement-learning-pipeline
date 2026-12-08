# Troubleshooting

Back to the [README](../README.md).

## Out of memory (OOM)

1. Reduce `per_device_train_batch_size`
2. Increase `gradient_accumulation_steps` proportionally
3. Ensure `gradient_checkpointing=True`
4. Ensure `use_liger_kernel=True`
5. For GRPO, lower `num_generations` or `max_completion_length` in `GRPOExtraConfig`
   (the per-device batch size must stay divisible by `num_generations`)

## Slow training

1. Ensure CUDA is properly installed: `python -c "import torch; print(torch.cuda.is_available())"`
2. Check GPU utilization: `nvidia-smi`
3. Verify `dataloader_num_workers` matches your CPU cores
4. Compare PyTorch's *reserved* memory (printed every step as `GB reserved`) with the
   card's physical VRAM. In the committed logs it exceeds the card (README *Hardware* block).
   Reserving more than physical VRAM only works if the driver backs the excess with system
   memory; NVIDIA's Windows driver exposes this as the "CUDA - Sysmem Fallback Policy" setting
   (documented e.g. by [Cognex](https://docs.cognex.com/deep-learning_400/web/EN/deep-learning/Content/Topics/optimization/gpu-disable-shared.htm)).
   Paging over PCIe would slow every step; this is a plausible but untested cause of the slow
   steps in the logs (README *Results*). Test: set "Prefer No Sysmem Fallback" and lower the
   batch size until training fits.
5. GRPO generates with plain `transformers` (`use_vllm=False`). TRL's docs call the model's own
   `generate` the bottleneck of online methods and offer vLLM generation instead, including a
   colocate mode that shares the training GPU
   ([TRL vLLM integration](https://huggingface.co/docs/trl/main/en/vllm_integration)); not tried here.

## Import errors

Ensure all dependencies are installed:

```bash
pip install -r requirements.txt --upgrade
```

## GRPO reward stays at 0 / "All reward functions returned None"

`accuracy_reward` could not parse the dataset's gold answer (e.g. `Yes`), so the sample has
no reward. See the README section *Unscorable ground truths* and
[configuration](configuration.md#grpo-configuration).
