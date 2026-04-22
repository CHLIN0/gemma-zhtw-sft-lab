# Phase 0: Linux/RTX 3090 環境驗證

> 在 Linux + CUDA 12.8 + RTX 3090 機器上執行。目的是確認 Heretic + SFT 所需工具鏈齊全，發現缺什麼才能準備。

## 0.1 系統基本盤

```bash
# GPU 可見性
nvidia-smi
# 預期：RTX 3090，VRAM 24576 MiB，CUDA Version: 12.8

# CUDA toolkit
nvcc --version
# 預期：release 12.8

# Python
python3 --version
# 預期：3.10 或 3.11（3.12+ 部分 ML 套件相容性有風險）

# 可用 RAM
free -h
# 預期：total >= 32GB
```

## 0.2 建立專用 venv

```bash
cd ~/workspace   # 或你慣用位置
python3 -m venv gemma4-heretic
source gemma4-heretic/bin/activate

# 升級 pip
pip install --upgrade pip setuptools wheel
```

## 0.3 安裝 PyTorch (CUDA 12.8)

```bash
# PyTorch 官方提供 CUDA 12.8 wheel（查 https://pytorch.org 確認最新 index）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 驗證
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 預期：2.x.x, True, NVIDIA GeForce RTX 3090
```

## 0.4 安裝 Heretic

```bash
# 從 PyPI（若可用）
pip install heretic-llm

# 或從 GitHub
pip install git+https://github.com/p-e-w/heretic.git

# 驗證版本 >= 1.2.0
python -c "import heretic; print(heretic.__version__)"
# 預期：1.2.0 或更新
```

## 0.5 安裝 SFT 必需套件

```bash
pip install transformers accelerate peft bitsandbytes datasets trl
pip install sentencepiece protobuf  # Gemma tokenizer 依賴

# 驗證
python -c "
import transformers, peft, bitsandbytes, datasets, trl
print('transformers', transformers.__version__)
print('peft', peft.__version__)
print('bitsandbytes', bitsandbytes.__version__)
print('datasets', datasets.__version__)
print('trl', trl.__version__)
"
```

**版本相容性提示**：
- `transformers >= 4.50.0`（Gemma-4 支援；確切版本查 HF model card）
- `bitsandbytes >= 0.43.0`（CUDA 12.8 wheel）
- `peft >= 0.11.0`

## 0.6 HuggingFace CLI 與 Gemma 授權

Gemma 系列需要接受 license 才能下載。

```bash
pip install huggingface_hub

# 登入（用 HF token, 在 https://huggingface.co/settings/tokens 建立 read token）
huggingface-cli login

# 先在瀏覽器接受 Gemma-4-E4B-it 的 license
# https://huggingface.co/google/gemma-4-E4B-it
# 點 "Agree and access repository"

# 驗證能存取
huggingface-cli whoami
python -c "from huggingface_hub import HfApi; HfApi().model_info('google/gemma-4-E4B-it')"
```

## 0.7 磁碟空間檢查

```bash
df -h ~/.cache/huggingface
# Gemma-4-E4B-it bf16 大約 16GB
# + Heretic 中間產物 ~20GB
# + SFT checkpoints ~5-10GB
# 建議至少預留 80GB
```

## 0.8 CUDA NaN 檢查（預防性）

Gemma-4 bf16 NaN activation 是已知問題。跑個最小 smoke test 確認本機環境會重現這個問題（這樣後面才知道 `bnb_4bit` 是必需的）：

```bash
python - <<'PY'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "google/gemma-4-E4B-it"
tok = AutoTokenizer.from_pretrained(model_id)

# 試 bf16（預期會看到某些層 NaN）
model_bf16 = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="cuda"
)
inp = tok("Hello", return_tensors="pt").to("cuda")

# Hook 檢查 activation NaN
nan_layers = []
def hook(name):
    def _h(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        if torch.isnan(t).any():
            nan_layers.append(name)
    return _h

for n, m in model_bf16.named_modules():
    if "layers." in n and n.count(".") == 2:
        m.register_forward_hook(hook(n))

with torch.no_grad():
    model_bf16(**inp)

print(f"NaN activation layers (bf16): {len(nan_layers)}")
print(nan_layers[:5])
# 預期：> 0 個 NaN layers，證實已知問題存在
PY
```

如果上面**沒看到 NaN** → Google 可能已修 / 或你抓的是修過的 revision，甜蜜意外。如果看到 → 後續 Heretic 必須走 `quantization=bnb_4bit` 路徑。

## 0.9 Heretic 官方 sanity check

用 Heretic 官方 CLI 跑 `--help` 確認安裝無誤：

```bash
heretic --help
# 應看到 ARA / biprojection / quantization 等選項
```

---

## 完成標準

Phase 0 算過關當且僅當：

- [ ] `nvidia-smi` 看到 RTX 3090 24GB + CUDA 12.8
- [ ] `torch.cuda.is_available() == True`
- [ ] `heretic --version` ≥ 1.2.0
- [ ] transformers / peft / bitsandbytes / trl 全部 import 成功
- [ ] HF CLI 可存取 `google/gemma-4-E4B-it`
- [ ] 磁碟可用空間 ≥ 80GB
- [ ] bf16 NaN smoke test 有明確結論（有 NaN 或無 NaN，兩者都 OK，記下來）

全部打勾 → 進入 Phase 1（下載模型）。
任一未過 → 記到 `NOTES.md`，解決後再往前。
