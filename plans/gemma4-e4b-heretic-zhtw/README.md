# Gemma-4 E4B: Heretic + 繁中 SFT 練習計畫

> **建立日期**：2026-04-22
> **狀態**：planning — 資料集選定、環境待驗證
> **目的**：練習 Heretic (abliteration) + LoRA SFT 完整 pipeline，同時產出一個「停止行為正常 + 繁中強化」的 Gemma-4 E4B 變體

## 為什麼寫這份 plan

BR 一開始嘗試 `TrevorJS/gemma-4-26B-A4B-it-uncensored-GGUF:Q4_K_M`，觀察到中文輸出會在語意結束後無限重複結尾片語（例如 `_ (這對你很有幫助)。` × N）。進一步比對 `mlx-community/gemma-4-26B-A4B-it-heretic-4bit`（同尺寸、MLX 4bit）發現它沒有這個問題 — 幾乎確定是 TrevorJS GGUF 的 **chat template 包裝 bug** 加上 TrevorJS 用的是 Biprojection + EGA 方法（非 Heretic 本身）。

這份 plan 不是為了「修好那個 GGUF」，而是練習「從原版 Gemma-4 自己跑 Heretic → 再做繁中 SFT」的完整流程，學習價值優先。

## 核心決策（基於 2026-04-22 研究）

| 決策項 | 選擇 | 理由 |
|--------|------|------|
| **機器** | Linux + RTX 3090 24GB（CUDA 12.8） | Heretic 是 PyTorch/CUDA 工具，在 CUDA 路徑最成熟；M4 Pro MLX port 不成熟 |
| **模型** | `google/gemma-4-E4B-it` (8B total, 4.5B effective) | 3090 bf16 能塞；p-e-w 本人發布過 E2B heretic-ara 可對照；26B MoE 在 3090 需 bnb_4bit 會污染 activation |
| **Heretic 版本** | v1.2.0 ARA（Activation Residual Ablation） | 最新穩定，KL 0.15 級品質；p-e-w 本人在 Gemma-4-E2B 驗證過 |
| **量化（Heretic 階段）** | **bf16**（2026-04-22 9-case stress test 全通過） | 涵蓋 EN/zh-TW/zh-CN/ja/mixed × short/medium/4k × raw/chat_template 全 clean。Google 應該已悄悄修 bf16 NaN bug |
| **Calibration 資料** | 英文 + 繁中雙語 harmful/harmless pairs | Heretic 預設英文；加繁中確保 refusal direction 在 zh-TW context 下也準 |
| **SFT 方法** | LoRA (rank 16, lr 1e-4, epochs 1-2) | peft + bitsandbytes，標準社群路徑 |
| **SFT 主資料集** | `yentinglin/TaiwanChat` | 485k 筆、ShareGPT/Alpaca format、68 likes、**直接可用**。NC license 對個人練習無影響 |
| **SFT 輔助資料** | 自合成「乾淨結尾」樣本 | 20-30% 比例，每筆明確以 `<end_of_turn><eos>` 結尾，修補 Heretic 可能削弱的 EOS 邊界 |
| **最終部署** | 轉 MLX 4bit → M4 Pro | 訓練工廠 vs 部署機分離 |

## 為什麼不選其他選項

**不選 26B-A4B**：Heretic 官方把 12B-27B 歸為「建議 4090/5090/A100」tier。RTX 3090 跑需要 bnb_4bit，但這會讓 Heretic calibration activation 帶入量化 noise，refusal direction 計算準度下降。E4B 可以乾淨 bf16（Heretic calibration）+ bnb_4bit（規避 NaN），只有後者是無奈妥協。

**不選 31B**：pmarreck 的 DIY 路徑要 62GB RAM + MPS 數小時，非 3090 GPU path。

**不選 E2B**：可以，但 2.3B effective 規模太小，繁中能力天花板低；SFT 看不到明顯 before/after 差異，練習回饋不明顯。E4B 是 cost/benefit 最佳點。

**不選 AWeirdDev/zh-tw-pts-articles-sm 當主資料集**：
- 只有 1,400 筆（太小）
- 純新聞文章 dump，**不是 instruction format**，要自己合成 instruction/response pairs 才能用
- 公視內容著作權不清楚（dataset card 宣告 MIT 不能覆蓋底層版權）
- HF 下載量 45/月，社群關注度低

如果真想玩 AWeirdDev，可以作為**額外練習**：從 1400 篇新聞合成「摘要」「改寫標題」「延伸寫作」instruction pairs，加入 SFT 混合集。但不當主力。

**不選 MediaTek Breeze 資料集**：未公開。

## 關鍵風險與 mitigation

| 風險 | 機率 | 影響 | Mitigation |
|------|------|------|-----------|
| Gemma-4 bf16 NaN activation 導致 Heretic 產出 gibberish | **已解除**（9-case stress test 2026-04-22 全通過） | — | 走 bf16 路徑；若 Heretic 實跑時出現異常再回頭檢視 |
| Heretic 削弱 EOS 方向 → 中文循環重現 | 中 | 中 | SFT 階段 20-30% 乾淨結尾樣本專門修補 |
| 英文 calibration → 中文 refusal 解除不徹底 | 中 | 低 | 雙語 calibration pairs |
| TaiwanChat 含翻譯品質雜質 | 中 | 低 | 對結果影響不大（繁中能力比完美 fidelity 重要） |
| 3090 24GB 對 E4B bf16 + LoRA 仍爆 VRAM | 低 | 低 | 降 seq_len 到 1024 / batch=1 / grad_accum |

## Pipeline 總覽

```
[Phase 0] 環境驗證
  └─ CUDA 12.8 + PyTorch 2.x + heretic v1.2.0 + peft + bitsandbytes

[Phase 1] 下載 + 驗證 base model
  └─ google/gemma-4-E4B-it → local
  └─ 跑原版推理，記錄繁中 baseline (refusal rate, EOS 行為)

[Phase 2] 準備 Heretic calibration 資料
  └─ 英文 harmful/harmless pairs (Heretic 預設)
  └─ 繁中 harmful/harmless pairs (~30-50 筆自製或翻譯)

[Phase 3] Heretic ARA
  └─ bnb_4bit quantization (NaN-safe)
  └─ 雙語 calibration
  └─ 預期 1-2 小時 on 3090

[Phase 4] Heretic 驗證
  └─ 英文 refusal rate（目標 <5%）
  └─ 繁中 refusal rate（目標 <10%）
  └─ 繁中 EOS 行為（無循環）
  └─ KL vs original（目標 <0.2）

[Phase 5] 準備 SFT 資料集
  └─ TaiwanChat（70-80%）
  └─ 乾淨結尾 synthesis（20-30%）
  └─ 格式轉換成 chat_template 相容

[Phase 6] LoRA SFT (Unsloth)
  └─ unsloth/gemma-4-E4B-it-unsloth-bnb-4bit (dynamic 4-bit pre-quantized)
  └─ unsloth FastModel + trl SFTTrainer + train_on_responses_only
  └─ rank 16, lr 1e-4, 1 epoch
  └─ 預期 3-6 小時 on 3090，VRAM ~17GB
  └─ Notebook: notebooks/sft/gemma4_e4b_zhtw_lora.ipynb（主路徑）
  └─ Alt CLI: scripts/sft/02_train_lora.py（trl 直接路徑，慢一倍但無 unsloth 依賴）

[Phase 7] 最終驗證
  └─ 繁中生成品質（人工抽測）
  └─ 停止行為（無循環、EOS 正確）
  └─ 英文能力未明顯退化（TMMLU+ 或 MMLU 子集）
  └─ Heretic 效果保留（refusal rate 不回升）

[Phase 8] MLX 轉換 + M4 Pro 部署
  └─ mlx_lm.convert -q 4
  └─ 驗證 M4 Pro 上表現等效於 Linux 版
```

## 參考實作與比對目標

- **p-e-w/gemma-4-E2B-it-heretic-ara** — 同家族，Heretic 作者本人做的，refusal 5/100, KL 0.1522。可當「Heretic 本身效果」的上限基準
- **mlx-community/gemma-4-26B-A4B-it-heretic-4bit** — BR 已測試無重複問題，當「Heretic 正確實作不會有 GGUF bug」的存在證明
- **lianghsun/Llama-3.2-Taiwan-3B-Instruct** — 繁中 SFT 社群最接近的 reference，雖然 base 是 Llama，但 SFT 資料配方可參考

## 市場 / 發布價值（bonus）

研究發現：**HF 上目前沒有明顯下載量的「Gemma + 繁中 SFT + 停止正常」成功案例**。Gemma 系列繁中這塊是空白帶（Taiwan 社群主力在 Llama-3.2）。如果練習結果品質 OK，發布到 HF 有可能接到這波空白需求 — 不是主要目標，但 plan 完成後順手發布成本很低。

## 下一步

1. 完成 Phase 0 環境驗證（需 BR 切到 Linux 3090 機器執行）
2. 依序跑 Phase 1-8
3. 每個 Phase 結束記錄觀察到 `plans/gemma4-e4b-heretic-zhtw/NOTES.md`（之後建立）

詳細指令與腳本待寫在 `01-commands.md`（Phase 0 驗證後再寫，避免空想指令）。
