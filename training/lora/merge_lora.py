"""合并 LoRA 适配器到基座，导出可直接部署的完整权重（可选，推理更快）。

    python -m training.lora.merge_lora \
        --model Qwen/Qwen3-14B --adapter training/artifacts/qwen3-lora-ops \
        --out training/artifacts/qwen3-ops-merged

合并后 ``LLM_MODEL`` 指向该目录即可（vLLM / OpenAI 兼容网关均可加载）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> int:
    parser = argparse.ArgumentParser(description="合并 LoRA 适配器")
    parser.add_argument("--model", default="Qwen/Qwen3-14B")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", default="training/artifacts/qwen3-ops-merged")
    parser.add_argument("--4bit", dest="load_4bit", action="store_true",
                        help="4bit 加载后先反量化再合并（显存不足时用）")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    kwargs = {"trust_remote_code": True, "device_map": "auto"}
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        kwargs["dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    (out_dir / "merge_meta.json").write_text(json.dumps({
        "base_model": args.model, "adapter": args.adapter, "load_4bit": args.load_4bit,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"合并完成：{out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
