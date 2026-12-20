# Training host

Training runs on the local RTX 5070 Ti (16 GB, Blackwell, compute capability sm_120) in a Windows 11 PC, inside WSL2 Ubuntu (`ml-ubuntu`), with PyTorch wheels built for CUDA 12.8. No rented GPU is planned.

## Stack

| layer | choice | notes |
|---|---|---|
| OS | Windows 11 host, WSL2 with Ubuntu (`ml-ubuntu`) | GPU access from WSL2 uses the Windows NVIDIA driver; keep it current enough for CUDA 12.8+ |
| Python | 3.10+ in a virtualenv inside the WSL2 filesystem | Keep repos on the Linux filesystem, not under `/mnt/c`, for I/O speed |
| PyTorch | `torch==2.11.0+cu128` from `requirements/torch-cu128.lock` | Install only with `--index-url https://download.pytorch.org/whl/cu128`. Never use `--extra-index-url`. |
| Libraries | transformers v5 (Qwen3.5), TRL, PEFT, datasets, accelerate | Hash-pinned in `requirements/train.lock` |
| Export | llama.cpp checkout pinned to `18e1bd7e513971330432b4d0f5b217cf5237dbc1` | `LLAMA_CPP=/path/to/llama.cpp`; export refuses a mismatched `git rev-parse HEAD` |

Install on the GPU host:

```bash
python -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r requirements/cpu.lock
pip install --require-hashes --no-deps -r requirements/torch-cu128.lock \
  --index-url https://download.pytorch.org/whl/cu128
pip install --require-hashes -r requirements/train.lock
pip install --no-deps -e .
```

Check the GPU is visible before training:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

Pin llama.cpp before the first export:

```bash
git clone https://github.com/ggml-org/llama.cpp.git ~/llama.cpp
git -C ~/llama.cpp checkout --detach 18e1bd7e513971330432b4d0f5b217cf5237dbc1
# build as usual, then:
export LLAMA_CPP=$HOME/llama.cpp
```

## Memory budget

The Lumen default is sized for 16 GB: bf16 LoRA, gradient checkpointing, micro-batch 1 with gradient accumulation 32 (effective batch 32), max sequence length 3072. Micro-batch 1 keeps Qwen3.5's 248,320-token vocab logits and gradients inside 16 GB. `scripts/run_or_resume.sh` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless that variable is already set.

## Shared with gaming

The PC is also used for games. The Lumen recipe enables the gaming guard:

```yaml
sft:
  gaming_guard:
    enabled: true
    command: [bash, scripts/gaming_guard.sh]
    processes: [BlackDesert64.exe, "Wow*.exe", MonsterHunterWilds.exe, "MonsterHunter*"]
    check_every_steps: 25
    busy_exit_code: 75
  schedule:
    timezone: Asia/Bangkok
    local_time: "04:00"
    label: ICT
```

The guard calls `/mnt/c/Windows/System32/tasklist.exe` from WSL2 by absolute path. `MLF_TASKLIST` is honoured only when `MLF_ALLOW_TEST_TASKLIST=1` (unit tests). Neither variable belongs on the training host. If a listed game is running, or the check cannot run, training saves a checkpoint and exits with code 75. Check the state by hand with `mlf guard-check --recipe <recipe>`.

Watched Windows image names:

- `BlackDesert64.exe`
- `Wow*.exe`
- `MonsterHunterWilds.exe`
- `MonsterHunter*`

## PC training schedule (04:00 ICT)

The shared PC starts or resumes training at **04:00 ICT** (`Asia/Bangkok`), matching the Windows Maintainer `ml-ubuntu` setup. ICT is UTC+7 with no daylight saving, so 04:00 ICT is 21:00 UTC the previous calendar day.

Use `scripts/run_or_resume.sh`. The script never runs `git pull` or `git fetch`. It refuses to start if `sft.gaming_guard.enabled` is false.

Windows Task Scheduler (host clock in ICT):

1. Trigger: daily at 04:00.
2. Action: `wsl.exe -d ml-ubuntu -- bash -lc 'cd ~/mobile-llm-finetune && bash scripts/run_or_resume.sh'`
3. If the task exits 75, the host was busy; the next 04:00 run resumes from the latest checkpoint.

WSL cron equivalent:

```cron
CRON_TZ=Asia/Bangkok
0 4 * * * cd $HOME/mobile-llm-finetune && bash scripts/run_or_resume.sh >> $HOME/mlf-train.log 2>&1
```

## Resuming

Checkpoints are written every `sft.checkpoint.save_steps` steps (default 200) under the recipe's `output_dir/sft/`. `--resume` continues from the latest one. Resume refuses if the recipe or the training data changed since the checkpoint. `scripts/run_or_resume.sh` resumes automatically when a checkpoint is already present.
