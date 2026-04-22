# gemma-zhtw-sft-lab

LoRA SFT pipeline for fine-tuning **Gemma-4 E4B** on **Traditional Chinese**
(yentinglin/TaiwanChat). Designed for **Windows + RTX 3090** (CUDA 12.8) with
Unsloth as the primary path; trl + peft direct path kept as a fallback.

Companion repo to [mlx-model-lab](https://github.com/BRlin-o/mlx-model-lab) —
this repo handles training (PyTorch / CUDA), mlx-model-lab handles MLX
conversion + inference on Apple Silicon.

## Hardware / OS

| Layer | Used |
|---|---|
| GPU | NVIDIA RTX 3090 (24 GB VRAM) |
| Driver | `>= 555` (CUDA 12.8 runtime) |
| OS | Windows 10/11 native (WSL2 also works) |
| Python | 3.12 (managed by uv) |

## Repo layout

```
.
├── envs/win-sft-3090/   # uv-managed Python venv setup (start here)
├── notebooks/sft/       # Unsloth training notebook (primary path)
├── scripts/sft/         # data prep + alt training + evaluation
└── plans/gemma4-e4b-heretic-zhtw/   # decision docs, recipe, phase notes
```

## Quick start

### 1. Set up the venv (once)

```powershell
# install uv if you haven't:
irm https://astral.sh/uv/install.ps1 | iex

# from repo root:
.\envs\win-sft-3090\setup.ps1
```

This creates `.venv-win-sft\`, installs the pinned stack (torch 2.11.0+cu128,
unsloth 2026.4.6, triton 3.6.0, xformers 0.0.35, bitsandbytes, trl, peft,
transformers, datasets), registers a Jupyter kernel, and runs a smoke test.

### 2. Prepare the dataset

```powershell
.\.venv-win-sft\Scripts\Activate.ps1
python scripts\sft\01_prepare_taiwanchat.py
```

Outputs to `data/sft/taiwanchat-filtered/` (gitignored). The three-layer filter
(source pool → refusal templates → simplified-Chinese ratio) typically yields
~120-140k samples from the raw 485k.

### 3. Train

```powershell
jupyter lab notebooks\sft\gemma4_e4b_zhtw_lora.ipynb
```

Pick the `Python (mlx-lab win-sft)` kernel and run the cells top-to-bottom.
Expect ~3-6 hours / 1 epoch on RTX 3090 with ~17 GB VRAM peak.

If Unsloth misbehaves, fall back to the trl direct path:
```powershell
python scripts\sft\02_train_lora.py
```

### 4. Evaluate

```powershell
python scripts\sft\03_evaluate.py --adapter-dir checkpoints\gemma4-e4b-zhtw-lora\final
```

Reports PPL, EOS termination rate, refusal rate, and loop detection.

## Key design notes

- **Gemma-4 token names**: chat template uses `<|turn>` (id=105) and `<turn|>`
  (id=106), **not** Gemma-3's `<start_of_turn>` / `<end_of_turn>` (which silently
  map to `<unk>`=3). All scripts and the notebook use the correct names — see
  `plans/gemma4-e4b-heretic-zhtw/05-sft-data-recipe.md` for the full token
  table and a verification snippet.
- **Why Unsloth as primary**: ~1.5x faster, ~60% less VRAM than trl + peft on
  this workload, plus a dedicated Gemma-4 chat template.
- **Why TaiwanChat over alternatives**: 485k samples, real ChatML format,
  community-validated. AWeirdDev/zh-tw-pts-articles-sm is news dump (not
  instruction format). See plan README for the full comparison.

## Status

Planning + scripts: done. Training run: pending (waiting on full dataset
prep + 3090 availability). See
[plans/gemma4-e4b-heretic-zhtw/README.md](plans/gemma4-e4b-heretic-zhtw/README.md)
for the 8-phase pipeline and current state.

## License

Private lab repo. No license declared. Code is for personal research; Gemma-4
weights and TaiwanChat dataset have their own licenses (Gemma terms of use;
TaiwanChat is CC-BY-NC-4.0 — non-commercial only).
