#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
打印微调参数量、训练耗时、显存占用等统计数据（用于报告定量分析）
"""

import json
from pathlib import Path

import torch
from diffusers import UNet2DConditionModel
from peft import PeftModel, get_peft_model
from peft import OFTConfig


def main():
    base_model = "runwayml/stable-diffusion-v1-5"
    model_path = Path("./oft-dog-model")

    # Total UNet parameters
    print("Loading UNet...")
    unet = UNet2DConditionModel.from_pretrained(base_model, subfolder="unet")
    total_params = sum(p.numel() for p in unet.parameters())

    # OFT trainable parameters
    oft_config = OFTConfig(
        oft_block_size=32,
        eps=6e-5,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet_oft = get_peft_model(unet, oft_config)
    trainable_params = sum(p.numel() for p in unet_oft.parameters() if p.requires_grad)
    # Or: sum(p.numel() for n, p in unet_oft.named_parameters() if "lora" in n or "oft" in n.lower())
    # For OFT, the trainable params are the adapter params
    trainable_params = sum(p.numel() for p in unet_oft.parameters() if p.requires_grad)

    pct = 100 * trainable_params / total_params
    print(f"\n=== Parameter Statistics ===")
    print(f"Total UNet parameters:     {total_params:,}")
    print(f"OFT trainable parameters:  {trainable_params:,}")
    print(f"Percentage:                {pct:.4f}%")

    # Training stats
    stats_path = model_path / "training_stats.json"
    if stats_path.exists():
        with open(stats_path) as f:
            stats = json.load(f)
        print(f"\n=== Training Statistics ===")
        print(f"Training time:  {stats['total_time_minutes']:.2f} min")
        print(f"Peak GPU memory: {stats['peak_gpu_memory_gb']:.3f} GB")
        print(f"Total steps:     {stats['max_train_steps']}")
    else:
        print(f"\n未找到 training_stats.json，请先运行完整训练")


if __name__ == "__main__":
    main()
