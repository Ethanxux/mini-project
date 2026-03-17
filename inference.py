#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DreamBooth OFT 微调模型推理脚本
加载微调后的 UNet 适配器并生成图片
"""

import argparse
import os
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from peft import PeftModel


def parse_args():
    parser = argparse.ArgumentParser(description="OFT DreamBooth 推理脚本")
    parser.add_argument(
        "--model_path",
        type=str,
        default="./oft-dog-model",
        help="微调后模型目录（或 checkpoint 目录，如 ./oft-dog-model/checkpoint-500）",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="runwayml/stable-diffusion-v1-5",
        help="基础 Stable Diffusion 模型",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="a photo of sks dog",
        help="生成图片的提示词（应与训练时 instance_prompt 一致）",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./generated_images",
        help="生成图片保存目录",
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=4,
        help="生成图片数量",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=25,
        help="推理步数",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="随机种子，不指定则随机",
    )
    return parser.parse_args()


def find_unet_path(model_path: Path) -> Path:
    """查找 unet 适配器路径，支持根目录或 checkpoint 子目录"""
    unet_path = model_path / "unet"
    if unet_path.exists() and (unet_path / "adapter_config.json").exists():
        return unet_path
    # 查找最新的 checkpoint
    checkpoints = sorted(
        model_path.glob("checkpoint-*/unet"),
        key=lambda p: int(p.parent.name.split("-")[1]),
    )
    if checkpoints:
        latest = checkpoints[-1]
        if (latest / "adapter_config.json").exists():
            return latest
    raise FileNotFoundError(
        f"未找到 unet 适配器: {model_path}\n"
        f"请指定路径，如: ./oft-dog-model 或 ./oft-dog-model/checkpoint-500"
    )


def main():
    args = parse_args()

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"模型路径不存在: {model_path}")

    unet_path = find_unet_path(model_path)
    print(f"使用适配器: {unet_path}")

    print(f"加载基础模型: {args.base_model}")
    pipe = StableDiffusionPipeline.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        safety_checker=None,
    )

    print(f"加载 OFT 适配器: {unet_path}")
    pipe.unet = PeftModel.from_pretrained(pipe.unet, str(unet_path))
    pipe = pipe.to("cuda")

    os.makedirs(args.output_dir, exist_ok=True)

    generator = None
    if args.seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(args.seed)

    print(f"生成 {args.num_images} 张图片，提示词: {args.prompt}")
    for i in range(args.num_images):
        image = pipe(
            args.prompt,
            num_inference_steps=args.num_inference_steps,
            generator=generator,
        ).images[0]

        out_path = Path(args.output_dir) / f"generated_{i:03d}.png"
        image.save(out_path)
        print(f"  已保存: {out_path}")

    print(f"\n完成！图片已保存至: {args.output_dir}")


if __name__ == "__main__":
    main()
