# Windows + RTX 3090 SFT venv (uv-managed)

Isolated Python environment for running the Gemma-4 E4B LoRA SFT notebook on a
Windows machine with an RTX 3090 (CUDA 12.8). Built on top of [uv](https://docs.astral.sh/uv/)
so the install is fast and the venv stays out of the way of any other Python
environment on the box.

## Why this exists

The training notebook (`notebooks/sft/gemma4_e4b_zhtw_lora.ipynb`) needs a
specific stack:

- torch 2.11.0 + cu128
- unsloth 2026.4.6 + unsloth_zoo
- triton 3.6.0, xformers 0.0.35, bitsandbytes
- trl, peft, transformers, datasets

Mixing these into an existing system Python or another project's venv tends to
explode (`triton` and `xformers` are particularly fussy). This folder pins the
known-good versions and installs them into a project-local `.venv-win-sft/`.

## Prereqs

- Windows 10/11
- NVIDIA driver `>= 555` (CUDA 12.8 runtime)
- `uv` installed:
  ```powershell
  irm https://astral.sh/uv/install.ps1 | iex
  ```
- (Optional, for the Gemma-4 tokenizer smoke check)
  ```powershell
  hf auth login    # or set HF_TOKEN env var
  ```

## One-shot install

From the project root (the folder that contains `notebooks/`, `scripts/`,
`envs/`, etc.):

```powershell
.\envs\win-sft-3090\setup.ps1
```

The script:

1. Creates `.venv-win-sft\` (Python 3.12, fetched by uv if missing).
2. Installs torch 2.11.0 from the cu128 wheel index.
3. Installs the rest of the stack from `requirements.txt`.
4. Registers a Jupyter kernel named **`Python (mlx-lab win-sft)`**.
5. Runs `smoke_test.py` to verify torch sees the GPU and every key import works.

## Re-entering the venv later

```powershell
.\.venv-win-sft\Scripts\Activate.ps1
```

To run just the smoke test again (e.g., after a driver update):

```powershell
python .\envs\win-sft-3090\smoke_test.py
```

## Using the notebook

```powershell
jupyter lab notebooks\sft\gemma4_e4b_zhtw_lora.ipynb
```

In the kernel picker, choose **`Python (mlx-lab win-sft)`**. The notebook uses
relative paths (`data/sft/...`, `checkpoints/...`) and assumes Jupyter is
launched from the project root.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `uv: command not found` | Install uv (see Prereqs). |
| `triton==3.6.0` wheel not found | Edit `requirements.txt`: replace `triton==3.6.0` with `triton-windows==3.6.0`. |
| Smoke test prints `CUDA not available` | torch landed on the CPU wheel — re-run setup and confirm `--index-url https://download.pytorch.org/whl/cu128` was honoured. |
| `python -m bitsandbytes` errors out | NVIDIA driver is too old; upgrade to `>= 555`. |
| Notebook can't see the kernel | Re-register: `python -m ipykernel install --user --name mlx-lab-win-sft --display-name "Python (mlx-lab win-sft)"` |
| Gemma-4 tokenizer check skipped | You haven't logged in to HuggingFace yet. Run `hf auth login` and re-run the smoke test. The model is gated. |

## Layout

```
envs/win-sft-3090/
├── README.md           # this file
├── requirements.txt    # pinned package list (torch installed separately)
├── setup.ps1           # one-shot install entry point
└── smoke_test.py       # post-install verification

# created by setup.ps1, lives at project root, gitignored:
.venv-win-sft/
```

## Sibling environments

This folder only covers the **Windows + RTX 3090 + SFT** path. If you later add
a Linux/3090 venv, an MLX/M-series venv, etc., put them under sibling folders
(`envs/linux-sft-3090/`, `envs/macos-mlx/`) following the same shape.
