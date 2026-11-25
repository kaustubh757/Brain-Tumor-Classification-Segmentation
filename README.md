# Brain Tumor Segmentation with ResUNet — BRISC

Educational/research implementation of binary brain-tumor segmentation using a 2D ResUNet in PyTorch and the BRISC MRI dataset.

## Dataset

Download BRISC2025 from Kaggle:
https://www.kaggle.com/datasets/briscdataset/brisc2025/

This project expects:

dataset/brisc2025/
└── segmentation_task/
    ├── train/
    │   ├── images/
    │   └── masks/
    └── test/
        ├── images/
        └── masks/

Images are JPG and masks are PNG with matching basenames.

## Setup — Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build if you have an NVIDIA GPU. See:
https://pytorch.org/get-started/locally/

Check your GPU:

```powershell
python check_gpu.py
```

## Run

1. Put BRISC under `dataset/brisc2025/`.
2. Check the dataset:

```powershell
python inspect_dataset.py
```

3. Train:

```powershell
python train.py --epochs 50 --batch-size 8 --image-size 256
```

For a small GPU:

```powershell
python train.py --epochs 30 --batch-size 4 --image-size 256
```

CPU test:

```powershell
python train.py --epochs 2 --batch-size 2 --image-size 128
```

4. Evaluate the untouched BRISC test set:

```powershell
python evaluate.py --checkpoint outputs/best_model.pth
```

5. Visualize predictions:

```powershell
python predict.py --checkpoint outputs/best_model.pth --num-images 6
```

## Outputs

Training creates:

- `outputs/best_model.pth`
- `outputs/history.csv`
- `outputs/training_curves.png`
- `outputs/test_metrics.csv`
- `outputs/predictions/`

## Model

ResUNet:
- residual encoder blocks
- max-pooling
- residual bottleneck
- transposed-convolution decoder
- U-Net skip connections
- one-channel binary segmentation output

Loss:
- Binary Cross Entropy with logits
- Dice loss
- combined as BCE + Dice

Metrics:
- Dice
- IoU
- precision
- recall

This is not a clinically validated diagnostic system.
