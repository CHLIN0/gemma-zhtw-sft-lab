# Windows + RTX 3090 SFT environment setup using uv
#
# Creates an isolated .venv-win-sft inside the project so the notebook's
# relative paths (data/sft/..., checkpoints/...) work without changes,
# and kernel selection in jupyter is unambiguous.
#
# Prereqs:
#   - Windows 10/11, NVIDIA driver >= 555 (CUDA 12.8 runtime)
#   - uv installed:  irm https://astral.sh/uv/install.ps1 | iex
#   - HF login if you want the smoke check to hit gemma-4 tokenizer:
#       hf auth login   (or set HF_TOKEN env var)
#
# Usage (from project root):
#   .\envs\win-sft-3090\setup.ps1
#
# To re-enter the venv later:
#   .\.venv-win-sft\Scripts\Activate.ps1

$ErrorActionPreference = "Stop"

$ScriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$VenvPath    = Join-Path $ProjectRoot ".venv-win-sft"
$ReqFile     = Join-Path $ScriptDir "requirements.txt"
$SmokeFile   = Join-Path $ScriptDir "smoke_test.py"

Set-Location $ProjectRoot
Write-Host "Project root: $ProjectRoot"

# 1. uv check
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host ""
    Write-Host "uv not found. Install with:" -ForegroundColor Yellow
    Write-Host "  irm https://astral.sh/uv/install.ps1 | iex"
    exit 1
}

# 2. Create venv (uv will fetch Python 3.12 if not on PATH)
if (Test-Path $VenvPath) {
    Write-Host "[1/5] venv exists at .venv-win-sft (skip create — delete folder for fresh install)"
} else {
    Write-Host "[1/5] Creating .venv-win-sft (Python 3.12) via uv..."
    uv venv $VenvPath --python 3.12
}

# 3. Activate
. (Join-Path $VenvPath "Scripts\Activate.ps1")

# 4. Install torch from CUDA 12.8 wheel index (must come before requirements.txt
#    so unsloth resolves against the right torch)
Write-Host "[2/5] Installing torch 2.11.0 (cu128)..."
uv pip install `
    torch==2.11.0 torchvision torchaudio `
    --index-url https://download.pytorch.org/whl/cu128

# 5. Install rest of stack
Write-Host "[3/5] Installing training stack from requirements.txt..."
uv pip install -r $ReqFile

# 6. Register Jupyter kernel
Write-Host "[4/5] Registering Jupyter kernel 'mlx-lab-win-sft'..."
python -m ipykernel install --user `
    --name mlx-lab-win-sft `
    --display-name "Python (mlx-lab win-sft)"

# 7. Smoke test
Write-Host "[5/5] Running smoke test..."
python $SmokeFile

Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host "Open notebook:   jupyter lab notebooks\sft\gemma4_e4b_zhtw_lora.ipynb"
Write-Host "Pick kernel:     'Python (mlx-lab win-sft)'"
Write-Host "Re-activate:     .\.venv-win-sft\Scripts\Activate.ps1"
