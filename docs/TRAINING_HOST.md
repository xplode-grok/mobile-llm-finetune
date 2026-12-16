# Training host

Training runs on the local RTX 5070 Ti (16 GB, Blackwell, compute capability sm_120) in a Windows 11 PC, inside WSL2 Ubuntu, with PyTorch wheels built for CUDA 12.8 or newer. No rented GPU is planned.

## Stack

| layer | choice | notes |
|---|---|---|
| OS | Windows 11 host, WSL2 with Ubuntu | GPU access from WSL2 uses the Windows NVIDIA driver; keep it current enough for CUDA 12.8+ |
| Python | 3.10+ in a virtualenv inside the WSL2 filesystem | Keep repos on the Linux filesystem, not under `/mnt/c`, for I/O speed |
| PyTorch | `torch>=2.7` with CUDA 12.8+ wheels | Earlier wheels lack sm_120 kernels |
| Libraries | transformers v5 (Qwen3.5), TRL, PEFT, datasets, accelerate | `pip install -e ".[train]"` |
| Export | llama.cpp checkout built inside WSL2 | `LLAMA_CPP=/path/to/llama.cpp` |

Check the GPU is visible before training:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

## Memory budget

The Lumen default is sized for 16 GB: bf16 LoRA, gradient checkpointing, micro-batch 2 with gradient accumulation 16 (effective batch 32), max sequence length 3072. If a run runs out of memory, lower `sft.train.per_device_batch` to 1 and raise `grad_accum` to 32 first.

## Shared with gaming

The PC is also used for games. Enable the gaming guard in the recipe:

```yaml
sft:
  gaming_guard:
    enabled: true
    command: [bash, scripts/gaming_guard.sh]
    processes: [BlackDesert64.exe, "Wow*.exe"]
    check_every_steps: 25
    busy_exit_code: 75
```

The guard calls `tasklist.exe` from WSL2. If a listed game is running, or the check cannot run, training saves a checkpoint and exits with code 75. A scheduler can then retry later with `mlf train --recipe <recipe> --resume`. Check the state by hand with `mlf guard-check --recipe <recipe>`.

## Resuming

Checkpoints are written every `sft.checkpoint.save_steps` steps (default 200) under the recipe's `output_dir/sft/`. `--resume` continues from the latest one. Resume refuses if the recipe or the training data changed since the checkpoint.
