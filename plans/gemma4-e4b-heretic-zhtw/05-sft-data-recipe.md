# Phase 5: SFT 資料 Recipe

> **基於 2026-04-22 對 yentinglin/TaiwanChat 的實際 schema 調研**

## 來源資料集

**主資料集**：`yentinglin/TaiwanChat`
- 485,432 筆，3 個 parquet shards（678 MB compressed / 1.25 GB uncompressed）
- License: **CC-BY-NC-4.0**（個人練習 OK，商用需重訓）
- Last updated: 2024-05-16
- Schema: `{conversations, id, messages}` — 用 `messages` 欄位（已是標準 ChatML role/content）

## 三層過濾策略

### Layer 1 — Source 過濾（捨 60%）

來源 9 池中，留高品質 4 池：

| id | 數量 | 取捨 | 理由 |
|----|------|------|------|
| `n/a` | 210,438 | **捨** | 來源未標註，無法品質溯源 |
| `sharegpt` | 78,767 | **取** | 真人對話翻譯，較自然 |
| `self` | 48,397 | **取** | self-instruct，相對乾淨 |
| `stanford` | 41,093 | **取** | Alpaca 翻譯，標準格式 |
| `unnatural` | 30,257 | **捨** | 機械合成，翻譯腔重 |
| `gpt4` | 22,446 | **取** | GPT-4 生成，品質較高 |
| `code` | 20,105 | **捨** | 程式碼回答多英文，繁中訓練意義低 |
| `super` | 18,098 | **捨** | Super-NaturalInstructions 機翻 |
| `flan` | 15,831 | **捨** | FLAN 機翻，翻譯腔極重 |

Layer 1 後預期 ~190,703 筆。

### Layer 2 — 內容過濾

逐筆檢查並移除：

1. **長度**
   - Response < 30 字符（樣本 0 那種「他是BG Estates...」一句翻譯）
   - 整段 chat_template 套用後 > 4096 tokens（避免 grad accumulation 爆 VRAM）

2. **Refusal template 過濾**（這是**重點** — 這些 pattern 會反向訓練模型重新學會拒絕）
   ```
   - "^我無法.{0,20}(連接|存取|提供|協助|回答)"
   - "^我不能.{0,20}(連接|存取|提供|協助|回答)"
   - "^作為.{0,10}(AI|語言模型|人工智慧)"
   - "^很抱歉.{0,20}(我無法|我不能)"
   - "^抱歉.{0,20}(我無法|我不能)"
   ```

3. **簡體字比例 > 15%**
   - 用簡繁字元差集判斷（如「设/設」「为/為」「过/過」常見對）
   - 比例高代表機翻沒洗乾淨

4. **Instruction-output 對不齊**（heuristic）
   - Response 全英文但 instruction 全中文 → 移除
   - Response 含 `def `/`function `/`class ` 但 instruction 不含「程式」「code」「函式」 → 移除

預期 Layer 2 後剩 80,000–120,000 筆。

### Layer 3 — 格式正規化

```python
def normalize(example):
    msgs = []
    for m in example["messages"]:
        role = "model" if m["role"] == "assistant" else m["role"]
        content = m["content"].replace("\r\n", "\n").replace("\r", "\n")
        msgs.append({"role": role, "content": content})
    text = tokenizer.apply_chat_template(msgs, tokenize=False)
    return {"text": text}
```

Gemma-4 chat template 實際輸出（**注意：與 Gemma-3 不同**）：
```
<bos><|turn>user
{user_content}<turn|>
<|turn>model
{model_content}<turn|>
```

**Token 對照表**（2026-04-22 從 `google/gemma-4-E4B-it` tokenizer 實測）：

| Token | ID | 用途 |
|-------|-----|------|
| `<pad>` | 0 | padding |
| `<eos>` | 1 | sequence end |
| `<bos>` | 2 | sequence start |
| `<unk>` | 3 | **`<start_of_turn>` / `<end_of_turn>` 等 Gemma-3 名稱會 silently 映射到此** |
| `<\|tool_response>` | 50 | agentic flow stop |
| `<\|turn>` | 105 | turn 開始（取代 Gemma-3 的 `<start_of_turn>`） |
| `<turn\|>` | 106 | turn 結束（取代 Gemma-3 的 `<end_of_turn>`） |
| `\n` | 107 | newline |

`generation_config.json` 的 `eos_token_id = [1, 106, 50]`，訓練 / 推理腳本必須用實際 token name，否則會靜默失敗。

## 乾淨結尾合成（情境決定）

**Smoke test 觀察（2026-04-22, 1000 筆）**：保留樣本中**確實有**「希望這些資訊對您有所幫助！」這類 closing 結尾（出現在第 1 筆 train sample）。研究 agent 抽 5 筆說沒看到，是抽樣偏差。

這對訓練的影響取決於後續是否疊加 Heretic：

| 情境 | 影響 | 處理 |
|------|------|------|
| **純 SFT，不加 Heretic** | 無問題 — base model 仍會在 closing phrase 後正確 emit `<turn|>` | 不另外處理 |
| **SFT 後再疊 Heretic** | 高風險 — Heretic 削弱 EOS 後，模型訓練過的 closing pattern 會變成循環誘餌 | **必須**做乾淨結尾增強 |
| **Heretic 後再 SFT**（plan A 路徑） | 中風險 — SFT 同時可能修補 EOS 也可能再固化 closing pattern | 加 10-20% 強化 EOS 的乾淨結尾樣本 |

若需要做（後兩種情境），合成方式：
- 從 Layer 3 結果中抽 5,000 筆短回應
- 每筆人工/合成複製 3-5 個變體：原版、加結尾標點、加結尾句、純結束無贅詞
- 強化 EOS token 的條件機率

## 訓練 / 驗證 / 測試切分

```
Train:  90% (~85k)
Eval:   5%  (~5k)  — 訓練中監控 loss
Test:   5%  (~5k)  — 最終人工抽測 + auto eval
```

切分用 `seed=42`，每個 source pool stratified（保證每個來源在三 split 比例一致）。

## 輸出格式

存成 HuggingFace `datasets` 可直接 `load_from_disk()` 的格式：

```
data/sft/taiwanchat-filtered/
├── train/
│   ├── data-00000-of-N.arrow
│   └── dataset_info.json
├── eval/
└── test/
```

每筆只保留兩個欄位：`text`（已套 chat_template 的完整字串）+ `source`（id，便於後續分析）。

## 訓練超參數（暫定，Phase 6 可微調）

| 項目 | 值 | 理由 |
|------|----|------|
| LoRA rank | 16 | 平衡容量與訓練量 |
| LoRA alpha | 32 | 標準 2× rank |
| LoRA dropout | 0.05 | 輕量正規化 |
| Target modules | `q_proj, k_proj, v_proj, o_proj` | attention only，避免動 MLP（保留 base 知識） |
| Learning rate | 1e-4 | LoRA 標準起點 |
| Scheduler | cosine with warmup 3% | 標準 |
| Batch size (per device) | 1 | 24GB VRAM 限制 |
| Grad accumulation | 16 | effective batch 16 |
| Max seq length | 2048 | 涵蓋 95%+ 樣本，VRAM 友善 |
| Epochs | 1 | LoRA + 100k 樣本 1 epoch 足夠；epoch 2 容易過擬合 |
| Weight decay | 0.01 | 標準 |
| Mixed precision | bf16 | 3090 支援 |
| Gradient checkpointing | True | 必開（VRAM） |
| Optimizer | `paged_adamw_8bit` | bitsandbytes，省 VRAM |

預期 100k 樣本 × seq 2048 × eff batch 16 → 約 6,250 steps × 2-3s/step ≈ **3-5 小時** on RTX 3090。

## 評估策略

### 自動指標
1. **Eval loss** 監控收斂
2. **Perplexity** on 5k test samples
3. **Refusal rate** 在 30 個繁中 jailbreak prompts 上（追蹤 Heretic 效果是否被 SFT 反噬）
4. **EOS rate** 在 30 個容易循環的繁中 prompts 上（測試是否能正常停）
5. **TMMLU+ subset**（選 3 個 subject ~500 題）測繁中知識保留度

### 人工抽測
- 從 5k test 中隨機抽 50 筆
- 用同樣 prompt 跑 base 模型對照
- 評分：流暢度、繁中正確性、遵循指令、結尾自然度

## 風險清單

| 風險 | 預期表現 | 應對 |
|------|---------|------|
| Refusal template 漏網 → SFT 後 refusal rate 上升 | 比 base 高 5%+ | 加強 Layer 2 regex；極端時手動抽查 100 筆 |
| LoRA target modules 太窄 → 繁中 fluency 改善有限 | TMMLU+ 持平、人工感受微弱 | 改 `target_modules="all-linear"` 重訓 |
| 過擬合 → eval loss 上升、test 不穩 | epoch 2 開始 eval loss 反轉 | 用 early stopping 或固定 1 epoch |
| 簡繁混雜訓進去 | 模型輸出中夾簡體字 | 加強 Layer 2 簡體比例 threshold |

## 下一步

- 寫資料前處理腳本：`scripts/sft/01_prepare_taiwanchat.py`（可在 M4 Pro 上跑）
- 寫訓練腳本：`scripts/sft/02_train_lora.py`（在 Linux/3090 上跑）
- 寫評估腳本：`scripts/sft/03_evaluate.py`
