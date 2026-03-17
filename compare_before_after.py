#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成 Before/After 对比图，用于报告定性分析
Before: 基础模型对 "a photo of sks dog" 的生成结果
After: 微调后模型对相同 prompt 的生成结果
"""

import argparse
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from peft import PeftModel


def find_unet_path(model_path: Path) -> Path:
    unet_path = model_path / "unet"
    if unet_path.exists() and (unet_path / "adapter_config.json").exists():
        return unet_path
    checkpoints = sorted(
        model_path.glob("checkpoint-*/unet"),
        key=lambda p: int(p.parent.name.split("-")[1]),
    )
    if checkpoints and (checkpoints[-1] / "adapter_config.json").exists():
        return checkpoints[-1]
    raise FileNotFoundError(f"未找到 OFT 适配器: {model_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="./oft-dog-model")
    parser.add_argument("--base_model", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--prompt", default="a photo of sks dog")
    parser.add_argument("--output_dir", default="./report_images")
    parser.add_argument("--num_images", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)

    # Before: base model only
    print("Loading base model (Before finetuning)...")
    pipe_base = StableDiffusionPipeline.from_pretrained(
        args.base_model, torch_dtype=torch.float16, safety_checker=None
    ).to("cuda")

    print(f"Generating {args.num_images} images (Before)...")
    for i in range(args.num_images):
        img = pipe_base(args.prompt, generator=generator).images[0]
        img.save(out_dir / f"before_{i:02d}.png")
    del pipe_base
    torch.cuda.empty_cache()

    # After: base model + OFT adapter
    model_path = Path(args.model_path)
    unet_path = find_unet_path(model_path)
    print("Loading fine-tuned model (After finetuning)...")
    pipe_ft = StableDiffusionPipeline.from_pretrained(
        args.base_model, torch_dtype=torch.float16, safety_checker=None
    )
    pipe_ft.unet = PeftModel.from_pretrained(pipe_ft.unet, str(unet_path))
    pipe_ft = pipe_ft.to("cuda")

    print(f"Generating {args.num_images} images (After)...")
    for i in range(args.num_images):
        img = pipe_ft(args.prompt, generator=generator).images[0]
        img.save(out_dir / f"after_{i:02d}.png")

    print(f"\n完成！图片已保存至: {out_dir}")
    print("  Before: before_00.png ~ before_03.png")
    print("  After:  after_00.png ~ after_03.png")


if __name__ == "__main__":
    main()
