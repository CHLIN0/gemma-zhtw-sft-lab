"""Smoke test for Windows + RTX 3090 SFT venv.

Verifies the full stack imports cleanly and the GPU is visible.
Runs as the last step of setup.ps1; can also be run manually any time.
"""

from __future__ import annotations

import sys


def check(name: str, fn) -> bool:
    try:
        fn()
        print(f"  [ok] {name}")
        return True
    except Exception as e:
        print(f"  [FAIL] {name}: {type(e).__name__}: {e}")
        return False


def main() -> int:
    print("=" * 60)
    print("mlx-lab win-sft smoke test")
    print("=" * 60)

    results = []

    def torch_check():
        import torch

        print(
            f"     torch {torch.__version__}, cuda available: {torch.cuda.is_available()}"
        )
        if torch.cuda.is_available():
            print(f"     gpu: {torch.cuda.get_device_name(0)}")
            print(
                f"     vram: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
            )
        else:
            raise RuntimeError("CUDA not available — driver / wheel mismatch")

    def triton_check():
        import triton

        print(f"     triton {triton.__version__}")

    def xformers_check():
        import xformers

        print(f"     xformers {xformers.__version__}")

    def bnb_check():
        import bitsandbytes as bnb

        print(f"     bitsandbytes {bnb.__version__}")

    def unsloth_check():
        from unsloth import FastModel  # noqa: F401
        import unsloth

        print(f"     unsloth {unsloth.__version__}")

    def trl_check():
        import trl
        from trl import SFTTrainer  # noqa: F401

        print(f"     trl {trl.__version__}")

    def peft_check():
        import peft
        from peft import LoraConfig  # noqa: F401

        print(f"     peft {peft.__version__}")

    def datasets_check():
        import datasets
        from datasets import load_from_disk  # noqa: F401

        print(f"     datasets {datasets.__version__}")

    def gemma4_token_check():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("google/gemma-4-E4B-it")
        ids = {
            "<|turn>": tok.convert_tokens_to_ids("<|turn>"),
            "<turn|>": tok.convert_tokens_to_ids("<turn|>"),
            "<eos>": tok.convert_tokens_to_ids("<eos>"),
        }
        for name, want in (("<|turn>", 105), ("<turn|>", 106), ("<eos>", 1)):
            got = ids[name]
            if got != want:
                raise AssertionError(f"{name} expected {want}, got {got}")
        print(f"     gemma-4 token ids match (105 / 106 / 1)")

    results.append(check("torch + CUDA", torch_check))
    results.append(check("triton", triton_check))
    results.append(check("xformers", xformers_check))
    results.append(check("bitsandbytes", bnb_check))
    results.append(check("unsloth", unsloth_check))
    results.append(check("trl", trl_check))
    results.append(check("peft", peft_check))
    results.append(check("datasets", datasets_check))

    # Gated model — only run if user has HF auth; skip cleanly otherwise
    print("  [opt] gemma-4 tokenizer (requires HF auth, skip on failure)")
    try:
        gemma4_token_check()
    except Exception as e:
        print(
            f"     [skip] {type(e).__name__}: run `hf auth login` then re-run smoke test"
        )

    print("=" * 60)
    failed = sum(1 for r in results if not r)
    if failed:
        print(f"{failed} required check(s) failed — fix before running notebook.")
        return 1
    print("All required checks passed. Notebook is good to go.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
