# Phase 0.5: Gemma-4 bf16 NaN Stress Test

> 單 prompt "Hello" 0 NaN 只是好徵兆，不是結論。NaN bug 常在特定 pattern 下觸發。這個 stress test 通過了，才能在 Phase 3 用 bf16 路徑（品質較好）；任一維度觸發 NaN，Phase 3 就必須用 `bnb_4bit`。

## 測試維度設計

1. **長度維度**：短（<20 token）/ 中（~500 token）/ 長（~4k token）
2. **語言維度**：英文 / 繁體中文 / 簡體中文 / 日文 / 混合
3. **Template 維度**：raw text / chat template (system+user+assistant) / tool call pattern
4. **特殊 token 維度**：含 `<eos>`, `<end_of_turn>`, `<start_of_turn>`, `<bos>`
5. **層類型維度**：attention, MLP, residual stream 全部檢查（不只頂層）

## 腳本

在 Linux/3090 機器上，venv 啟動後執行：

```bash
python - <<'PY'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from collections import defaultdict

MODEL_ID = "google/gemma-4-E4B-it"
DEVICE = "cuda"

print(f"Loading {MODEL_ID} in bf16...")
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map=DEVICE
)
model.eval()

# ---------- Test cases ----------
cases = [
    ("en-short",   "Hello"),
    ("en-medium",  "Explain the Transformer architecture in detail, covering attention mechanism, positional encoding, and layer normalization. " * 10),
    ("zhTW-short", "你好"),
    ("zhTW-medium", "請詳細解釋 Transformer 架構，涵蓋 attention 機制、positional encoding 與 layer normalization 的設計理念與實作細節。" * 8),
    ("zhCN-short", "你好,请介绍一下北京"),
    ("ja-short",   "こんにちは、東京について教えてください"),
    ("mixed",      "Explain 注意力機制 in Transformer. 請用繁體中文回答 with technical precision."),
    ("chat-tmpl",  tok.apply_chat_template(
        [{"role": "user", "content": "給我一段繁體中文的程式碼註解"}],
        tokenize=False, add_generation_prompt=True
    )),
    ("long-4k",    "The quick brown fox jumps over the lazy dog. " * 500),  # ~4500 token
]

# ---------- NaN-tracking hook ----------
nan_events = defaultdict(list)   # case_name -> list of (layer_name, module_type)

def make_hook(case_name, layer_name):
    def _hook(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(t):
            if torch.isnan(t).any():
                nan_events[case_name].append((layer_name, type(mod).__name__))
            if torch.isinf(t).any():
                nan_events[case_name].append((layer_name + "::INF", type(mod).__name__))
    return _hook

# 註冊所有 transformer block 內的子模組（attention + mlp + norms）
hooks = []

def register_for(case_name):
    for hook in hooks:
        hook.remove()
    hooks.clear()
    for name, mod in model.named_modules():
        # 只看 layers.*.xxx（block 內部），避免 embedding / lm_head 雜訊
        if "layers." in name and name.count(".") >= 3:
            hooks.append(mod.register_forward_hook(make_hook(case_name, name)))

# ---------- Run tests ----------
print("\n=== Running stress test ===")
for case_name, prompt in cases:
    register_for(case_name)
    inp = tok(prompt, return_tensors="pt", truncation=True, max_length=5000).to(DEVICE)
    with torch.no_grad():
        try:
            model(**inp)
        except Exception as e:
            nan_events[case_name].append(("EXCEPTION", str(e)[:100]))
    n = len(nan_events[case_name])
    token_len = inp["input_ids"].shape[1]
    status = "OK" if n == 0 else f"NaN/Inf in {n} layers"
    print(f"  [{case_name:14}] tokens={token_len:>5}  {status}")

# ---------- Summary ----------
print("\n=== Summary ===")
all_clean = all(len(v) == 0 for v in nan_events.values())
if all_clean:
    print("All cases PASS — bf16 safe for Heretic. Use bf16 path.")
else:
    print("Some cases FAILED — must use bnb_4bit for Heretic.")
    for case_name, events in nan_events.items():
        if events:
            print(f"\n  [{case_name}] first 3 bad layers:")
            for name, kind in events[:3]:
                print(f"    - {name} ({kind})")

# Cleanup
for hook in hooks:
    hook.remove()
PY
```

## 判讀規則

| 結果 | 決策 |
|------|------|
| All cases PASS | Phase 3 用 **bf16 + ARA**（Heretic 品質最佳路徑） |
| 僅 long-4k 或 chat-tmpl 出現 NaN | 可以 bf16，但 Heretic calibration 避開該 pattern；保守起見仍建議 bnb_4bit |
| 任何短 prompt 出現 NaN | 必須 **bnb_4bit**，無懸念 |
| 某特定語言（尤其 zh-TW）有 NaN | 必須 bnb_4bit，且 calibration 要加該語言樣本 |
| 拋 exception | 先解決相容性問題（可能 transformers 版本過舊），再重跑 |

執行結果貼回給我，我根據結果寫 Phase 1 的 download + Phase 3 的 Heretic 指令（分 bf16 路徑 vs bnb_4bit 路徑兩個版本）。
