# DreamBooth Fine-tuning with Orthogonal Finetuning (OFT)

Subject-specific image generation using DreamBooth and Orthogonal Finetuning on Stable Diffusion v1.5.

## Overview

This project fine-tunes the UNet of Stable Diffusion v1.5 with OFT (Orthogonal Finetuning) for DreamBooth-style personalization. Only ~0.18% of parameters are trainable, enabling efficient training with minimal GPU memory.

- **Base model**: [runwayml/stable-diffusion-v1-5](https://huggingface.co/runwayml/stable-diffusion-v1-5)
- **Method**: OFT on attention layers (`to_q`, `to_k`, `to_v`, `to_out.0`)
- **Training data**: PetImages/Dog (or custom images)

## Requirements

- Python 3.10+
- PyTorch, torchvision
- diffusers, transformers, accelerate
- peft (OFT support)
- matplotlib (for loss curve)

## Installation

```bash
conda create -n mini python=3.10
conda activate mini
pip install torch torchvision diffusers transformers accelerate peft matplotlib
```

## Usage

### 1. Prepare Training Data

Place your images in `my_data/PetImages/Dog/` (or edit `INSTANCE_DIR` in `train.sh`). Each image will be conditioned on the instance prompt.

### 2. Train

```bash
./train.sh
```

Or manually:

```bash
accelerate launch train_dreambooth.py \
  --pretrained_model_name_or_path=runwayml/stable-diffusion-v1-5 \
  --instance_data_dir=./my_data/PetImages/Dog \
  --output_dir=./oft-dog-model \
  --instance_prompt="a photo of sks dog" \
  --resolution=512 \
  --max_train_steps=500
```

### 3. Inference

```bash
./infer.sh
```

Or with options:

```bash
python inference.py --prompt "a photo of sks dog" --num_images 4 --output_dir ./generated_images
```

### 4. Before/After Comparison

Generate comparison images for the report:

```bash
python compare_before_after.py --output_dir report/figs
```

### 5. Loss Curve

Plot training loss (requires `loss_log.csv` from training):

```bash
python plot_loss.py --log_path oft-dog-model/loss_log.csv --output report/figs/loss_curve.png
```

### 6. Report

Compile the LaTeX report:

```bash
cd report && pdflatex main.tex
```

## Project Structure

```
mini-project/
├── train_dreambooth.py    # Main training script (DreamBooth + OFT)
├── train_oft.py           # Simplified OFT training example
├── inference.py           # Inference script
├── compare_before_after.py # Generate before/after comparison images
├── plot_loss.py           # Plot training loss curve
├── print_stats.py         # Print parameter count and training stats
├── train.sh               # Training launcher
├── infer.sh               # Inference launcher
├── report/
│   ├── main.tex           # LaTeX report
│   └── figs/              # Report figures
└── my_data/
    └── PetImages/Dog/     # Training images
```

## Outputs

After training:

- `oft-dog-model/` — OFT adapter weights and checkpoints
- `oft-dog-model/loss_log.csv` — Loss values (every 10 steps)
- `oft-dog-model/training_stats.json` — Training time, peak GPU memory

## License

See the base model licenses: [Stable Diffusion](https://huggingface.co/runwayml/stable-diffusion-v1-5), [DreamBooth](https://github.com/huggingface/diffusers).

## Repository

[https://github.com/Ethanxux/mini-project](https://github.com/Ethanxux/mini-project)
