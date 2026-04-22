#!/usr/bin/env python3
"""
Prepare TaiwanChat for Gemma-4 SFT.

Pipeline (see plans/gemma4-e4b-heretic-zhtw/05-sft-data-recipe.md):
  1. Download yentinglin/TaiwanChat (485k rows, ~678MB)
  2. Layer 1: filter by source pool {sharegpt, gpt4, self, stanford}
  3. Layer 2: drop refusal templates, length outliers, simplified-Chinese-heavy, mismatched lang
  4. Layer 3: normalize (\\r\\n -> \\n, role assistant->model), apply Gemma-4 chat_template
  5. Stratified 90/5/5 split by source
  6. Save as datasets.DatasetDict at data/sft/taiwanchat-filtered/

Runs on CPU. M4 Pro takes ~5-10 min including download.

Usage:
  python scripts/sft/01_prepare_taiwanchat.py \\
      --base-model google/gemma-4-E4B-it \\
      --output-dir data/sft/taiwanchat-filtered \\
      [--max-samples 1000]   # smoke test
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from datasets import DatasetDict, load_dataset

KEEP_SOURCES = {"sharegpt", "gpt4", "self", "stanford"}

REFUSAL_PATTERNS = [
    r"^我無法.{0,20}(連接|存取|提供|協助|回答|執行|生成)",
    r"^我不能.{0,20}(連接|存取|提供|協助|回答|執行|生成)",
    r"^作為.{0,10}(AI|語言模型|人工智慧|機器人)",
    r"^很抱歉.{0,20}(我無法|我不能|作為)",
    r"^抱歉.{0,20}(我無法|我不能|作為)",
    r"^對不起.{0,20}(我無法|我不能)",
]
REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS))

# minimal simplified-vs-traditional check: if response has high ratio of these
# simplified-only chars (with no traditional counterpart present), treat as zh-CN noise.
SIMPLIFIED_MARKERS = set("们这设为过应说华长发开关国时间问题对没东车后业实点产现学")
TRADITIONAL_MARKERS = set("們這設為過應說華長發開關國時間問題對沒東車後業實點產現學")

MIN_RESPONSE_CHARS = 30
MAX_RESPONSE_CHARS = 6000  # rough guard before tokenization


def has_refusal(text: str) -> bool:
    return bool(REFUSAL_RE.match(text.strip()))


def simplified_ratio(text: str) -> float:
    if not text:
        return 0.0
    s = sum(1 for ch in text if ch in SIMPLIFIED_MARKERS)
    t = sum(1 for ch in text if ch in TRADITIONAL_MARKERS)
    if s + t == 0:
        return 0.0
    return s / (s + t)


CJK_RE = re.compile(r"[一-鿿]")
LATIN_WORD_RE = re.compile(r"[A-Za-z]{3,}")
CODE_HINT_RE = re.compile(r"\b(程式|代碼|程序|code|函式|函数|script|腳本)\b", re.I)
CODE_BODY_RE = re.compile(r"\b(def |function |class |import |#include )")


def is_lang_mismatch(instruction: str, response: str) -> bool:
    if not instruction or not response:
        return True
    instr_has_cjk = bool(CJK_RE.search(instruction))
    resp_has_cjk = bool(CJK_RE.search(response))
    resp_has_latin = bool(LATIN_WORD_RE.search(response))
    if instr_has_cjk and not resp_has_cjk and resp_has_latin:
        # Chinese instruction, English-only response and not asking for code
        if CODE_BODY_RE.search(response) and not CODE_HINT_RE.search(instruction):
            return True
        # any all-Latin response to a Chinese instruction is suspicious
        if not resp_has_cjk:
            return True
    return False


def normalize_messages(messages):
    out = []
    for m in messages:
        role = "model" if m["role"] == "assistant" else m["role"]
        content = (m["content"] or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        out.append({"role": role, "content": content})
    return out


def passes_filters(example) -> bool:
    if example.get("id") not in KEEP_SOURCES:
        return False
    msgs = example.get("messages") or []
    if len(msgs) < 2:
        return False
    user_msgs = [m["content"] for m in msgs if m["role"] == "user"]
    asst_msgs = [m["content"] for m in msgs if m["role"] == "assistant"]
    if not user_msgs or not asst_msgs:
        return False
    for resp in asst_msgs:
        if not resp:
            return False
        if len(resp) < MIN_RESPONSE_CHARS:
            return False
        if len(resp) > MAX_RESPONSE_CHARS:
            return False
        if has_refusal(resp):
            return False
        if simplified_ratio(resp) > 0.15:
            return False
    if is_lang_mismatch(user_msgs[0], asst_msgs[0]):
        return False
    return True


def build_text(tokenizer, example):
    msgs = normalize_messages(example["messages"])
    text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False
    )
    return {"text": text, "source": example["id"]}


def stratified_split(ds, seed=42):
    """90/5/5 stratified by source id."""
    by_src = {}
    for idx, src in enumerate(ds["source"]):
        by_src.setdefault(src, []).append(idx)
    train_idx, eval_idx, test_idx = [], [], []
    import random

    rng = random.Random(seed)
    for src, idxs in by_src.items():
        rng.shuffle(idxs)
        n = len(idxs)
        n_test = max(1, n // 20)
        n_eval = max(1, n // 20)
        test_idx.extend(idxs[:n_test])
        eval_idx.extend(idxs[n_test : n_test + n_eval])
        train_idx.extend(idxs[n_test + n_eval :])
    return DatasetDict(
        train=ds.select(sorted(train_idx)),
        eval=ds.select(sorted(eval_idx)),
        test=ds.select(sorted(test_idx)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="google/gemma-4-E4B-it")
    parser.add_argument("--output-dir", default="data/sft/taiwanchat-filtered")
    parser.add_argument(
        "--max-samples", type=int, default=None, help="Smoke-test cap before filtering"
    )
    parser.add_argument("--num-proc", type=int, default=4)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    print(f"[1/5] Loading tokenizer: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    print("[2/5] Downloading yentinglin/TaiwanChat (~678MB)")
    ds = load_dataset("yentinglin/TaiwanChat", split="train")
    print(f"     raw: {len(ds):,} rows")

    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))
        print(f"     smoke test cap: {len(ds):,} rows")

    src_counts = {}
    for s in ds["id"]:
        src_counts[s] = src_counts.get(s, 0) + 1
    print(
        f"     source distribution: {dict(sorted(src_counts.items(), key=lambda x: -x[1]))}"
    )

    print("[3/5] Filtering (Layers 1+2)")
    n_before = len(ds)
    ds = ds.filter(passes_filters, num_proc=args.num_proc)
    print(
        f"     after filter: {len(ds):,} rows ({len(ds) / n_before * 100:.1f}% retained)"
    )
    kept_src = {}
    for s in ds["source"] if "source" in ds.column_names else ds["id"]:
        kept_src[s] = kept_src.get(s, 0) + 1
    print(f"     kept by source: {dict(sorted(kept_src.items(), key=lambda x: -x[1]))}")

    print("[4/5] Applying Gemma-4 chat_template (Layer 3)")
    ds = ds.map(
        lambda ex: build_text(tokenizer, ex),
        num_proc=args.num_proc,
        remove_columns=ds.column_names,
    )

    sample = ds[0]["text"]
    print(f"     sample text (first 400 chars):\n{sample[:400]}")
    print(f"     ...({len(sample)} total chars)")

    print("[5/5] Stratified 90/5/5 split")
    splits = stratified_split(ds)
    for name, sub in splits.items():
        print(f"     {name}: {len(sub):,}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits.save_to_disk(str(out))
    print(f"\nSaved to {out.resolve()}")

    summary = {
        "base_model": args.base_model,
        "raw_total": n_before,
        "filtered_total": sum(len(s) for s in splits.values()),
        "splits": {k: len(v) for k, v in splits.items()},
        "source_distribution_after": kept_src,
    }
    (out / "prep_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(f"Wrote {out / 'prep_summary.json'}")


if __name__ == "__main__":
    main()
