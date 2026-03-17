#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
绘制 DreamBooth 训练 Loss 曲线
支持从 loss_log.csv 或 tensorboard 日志读取
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="绘制训练 Loss 曲线")
    parser.add_argument(
        "--log_path",
        type=str,
        default="./oft-dog-model/loss_log.csv",
        help="loss_log.csv 路径",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./loss_curve.png",
        help="输出图片路径",
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=0.0,
        help="指数移动平均平滑系数 (0-1)，0 表示不平滑",
    )
    return parser.parse_args()


def load_loss_csv(path: Path):
    """从 CSV 加载 step, loss, lr"""
    steps, losses, lrs = [], [], []
    with open(path) as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 2:
                steps.append(int(parts[0]))
                losses.append(float(parts[1]))
                lrs.append(float(parts[2]) if len(parts) > 2 else 0)
    return steps, losses, lrs


def smooth(values, alpha):
    """指数移动平均"""
    result = [values[0]]
    for v in values[1:]:
        result.append(alpha * result[-1] + (1 - alpha) * v)
    return result


def main():
    args = parse_args()
    log_path = Path(args.log_path)

    if not log_path.exists():
        print(f"未找到 loss 日志: {log_path}")
        print("请先运行训练 (./run.sh)，训练时会自动保存 loss_log.csv")
        return

    steps, losses, lrs = load_loss_csv(log_path)
    if not steps:
        print("loss 日志为空")
        return

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")

    loss_plot = losses
    if args.smooth > 0:
        loss_plot = smooth(losses, args.smooth)

    ax1.plot(steps, loss_plot, color="tab:red", alpha=0.8, label="Loss")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    if lrs and any(lr > 0 for lr in lrs):
        ax2 = ax1.twinx()
        ax2.set_ylabel("Learning Rate", color="tab:blue")
        ax2.plot(steps, lrs, color="tab:blue", alpha=0.4, linewidth=0.8, label="LR")
        ax2.tick_params(axis="y", labelcolor="tab:blue")

    plt.title("DreamBooth OFT Training Loss Curve")
    fig.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"已保存: {args.output}")


if __name__ == "__main__":
    main()
