import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from base_main import build_resnet_detector
from training import validate
from attacks import ifgsm_attack, IMAGENET_MEAN, IMAGENET_STD


def set_bn_eval(module):
    """Keep BatchNorm running stats frozen to prevent train/val drift."""
    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
        module.eval()


def get_clean_adv_loaders(data_dir: str, batch_size: int = 32, num_workers: int = 4):
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_transforms)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, "valid"), transform=val_transforms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader


def train_one_epoch_pgd(model, loader, criterion, optimizer, device, eps=4 / 255):
    running_loss = 0.0
    clean_correct = 0
    adv_correct = 0
    total = 0

    for images, labels in tqdm(loader, desc=f"PGD Train (eps={eps*255:.0f}/255)", leave=False):
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        # 1. Multi-step I-FGSM/PGD attack (prevents single-step FGSM gradient masking)
        model.eval()
        adv_images = ifgsm_attack(model, images, labels, eps=eps, alpha=eps / 3, steps=5)

        # 2. Update weights while keeping BatchNorm running stats frozen
        model.train()
        model.apply(set_bn_eval)
        optimizer.zero_grad()

        clean_outputs = model(images)
        adv_outputs = model(adv_images)

        smooth_labels = labels * 0.9 + 0.05
        loss = 0.3 * criterion(clean_outputs, smooth_labels) + 0.7 * criterion(adv_outputs, smooth_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        clean_correct += ((torch.sigmoid(clean_outputs) >= 0.5).float() == labels).sum().item()
        adv_correct += ((torch.sigmoid(adv_outputs) >= 0.5).float() == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, clean_correct / total, adv_correct / total


def validate_robust(model, loader, criterion, device, eps=4 / 255):
    model.eval()
    clean_loss, clean_acc = validate(model, loader, criterion, device)

    adv_correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="Validating Adv", leave=False):
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        adv_images = ifgsm_attack(model, images, labels, eps=eps, alpha=eps / 4, steps=7)

        with torch.no_grad():
            outputs = model(adv_images)
            preds = (torch.sigmoid(outputs) >= 0.5).float()
            adv_correct += (preds == labels).sum().item()
            total += labels.size(0)

    return clean_loss, clean_acc, adv_correct / total


def main():
    DATA_DIR = "./data/archive/rvf10k"
    BASELINE_PATH = "checkpoints/best_resnet_deepfake.pth"
    SAVE_PATH = "checkpoints/robust_resnet_deepfake.pth"
    BATCH_SIZE = 32
    EPOCHS = 6
    EPS = 4 / 255

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PGD Adversarial Training on: {device} | eps={EPS*255:.0f}/255")

    train_loader, val_loader = get_clean_adv_loaders(DATA_DIR, batch_size=BATCH_SIZE, num_workers=4)

    model = build_resnet_detector(pretrained=False, freeze_backbone=False).to(device)
    model.load_state_dict(torch.load(BASELINE_PATH, map_location=device))

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)

    _, init_clean, init_adv = validate_robust(model, val_loader, criterion, device, eps=EPS)
    print(f"Baseline Check -> Val Clean: {init_clean:.4f} | Val Adv (4/255): {init_adv:.4f}")

    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    best_score = 0.0

    for epoch in range(1, EPOCHS + 1):
        train_loss, tr_clean, tr_adv = train_one_epoch_pgd(
            model, train_loader, criterion, optimizer, device, eps=EPS
        )
        val_loss, val_clean, val_adv = validate_robust(
            model, val_loader, criterion, device, eps=EPS
        )

        score = 0.5 * (val_clean + val_adv)
        print(
            f"Epoch [{epoch}/{EPOCHS}] | Loss: {train_loss:.4f} | "
            f"Train Clean/Adv: {tr_clean:.4f}/{tr_adv:.4f} | "
            f"Val Clean/Adv (4/255): {val_clean:.4f}/{val_adv:.4f}"
        )

        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"--> Saved new robust model (Val Clean: {val_clean:.4f}, Val Adv: {val_adv:.4f})")


if __name__ == "__main__":
    main()