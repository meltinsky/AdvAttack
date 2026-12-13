import torch
import torch.nn as nn
from torchvision import models
from AdvAttack.training import get_dataloaders, run_training


def build_resnet_detector(pretrained: bool = True, freeze_backbone: bool = False):
    """Loads ResNet-50 and replaces the final layer for binary classification."""
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace the final fully connected layer (2048 -> 1 output logit)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 1)
    )
    return model


def main():
    # Hyperparameters & Paths
    DATA_DIR = "./data/archive/rvf10k"  # Update this to your extracted Kaggle dataset path
    BATCH_SIZE = 32
    EPOCHS = 10
    LEARNING_RATE = 1e-4
    NUM_WORKERS = 4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Prepare Data
    train_loader, val_loader = get_dataloaders(
        data_dir=DATA_DIR, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS
    )

    # 2. Initialize Model
    model = build_resnet_detector(pretrained=True, freeze_backbone=False)
    model = model.to(device)

    # 3. Train Model
    run_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS,
        lr=LEARNING_RATE,
        device=device,
    )


if __name__ == "__main__":
    main()