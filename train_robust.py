import os
import torch
import torch.nn as nn
from tqdm import tqdm

from base_main import build_resnet_detector
from training import get_dataloaders, validate
from attacks import fgsm_attack, ifgsm_attack


def set_bn_eval(module):
    """Keep BatchNorm running_mean and running_var frozen during adversarial fine-tuning."""
    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
        module.eval()


def train_one_epoch_adversarial(model, loader, criterion, optimizer, device, eps):
    running_loss = 0.0
    clean_correct = 0
    adv_correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(
        tqdm(loader, desc=f"Adv Train (eps={eps*255:.1f}/255)", leave=False)
    ):
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        # 1. Craft adversarial examples in eval mode
        model.eval()
        if batch_idx % 2 == 0:
            adv_images = ifgsm_attack(model, images, labels, eps=eps, alpha=eps / 2.5, steps=5)
        else:
            adv_images = fgsm_attack(model, images, labels, eps=eps)

        # 2. Train weights while keeping BatchNorm stats stable
        model.train()
        model.apply(set_bn_eval)
        optimizer.zero_grad()

        clean_outputs = model(images)
        adv_outputs = model(adv_images)

        # Smooth targets (0.0 -> 0.05, 1.0 -> 0.95) to prevent extreme logit gradients
        smooth_labels = labels * 0.9 + 0.05

        loss = 0.5 * criterion(clean_outputs, smooth_labels) + 0.5 * criterion(adv_outputs, smooth_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        clean_correct += ((torch.sigmoid(clean_outputs) >= 0.5).float() == labels).sum().item()
        adv_correct += ((torch.sigmoid(adv_outputs) >= 0.5).float() == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, clean_correct / total, adv_correct / total


def validate_robust(model, loader, criterion, device, eps=8 / 255):
    model.eval()
    clean_loss, clean_acc = validate(model, loader, criterion, device)

    adv_correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="Validating Adv", leave=False):
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        adv_images = ifgsm_attack(model, images, labels, eps=eps, alpha=2 / 255, steps=10)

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
    TARGET_EPS = 8 / 255

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Adversarial Fine-Tuning on device: {device}")

    train_loader, val_loader = get_dataloaders(
        data_dir=DATA_DIR, batch_size=BATCH_SIZE, num_workers=4
    )

    # Load the trained 98.87% baseline detector
    model = build_resnet_detector(pretrained=False, freeze_backbone=False).to(device)
    model.load_state_dict(torch.load(BASELINE_PATH, map_location=device))

    criterion = nn.BCEWithLogitsLoss()

    # Differential learning rate: gentle on backbone, faster on classification head
    fc_params = list(model.fc.parameters())
    fc_ids = set(map(id, fc_params))
    backbone_params = [p for p in model.parameters() if id(p) not in fc_ids]

    optimizer = torch.optim.SGD(
        [
            {"params": backbone_params, "lr": 1e-4},
            {"params": fc_params, "lr": 1e-3},
        ],
        momentum=0.9,
        weight_decay=1e-4,
    )

    _, init_clean, init_adv = validate_robust(model, val_loader, criterion, device, eps=TARGET_EPS)
    print(f"Baseline Check -> Val Clean: {init_clean:.4f} | Val Adv (8/255): {init_adv:.4f}")

    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    best_robust_score = 0.0
    eps_schedule = [2 / 255, 4 / 255, 6 / 255, 8 / 255, 8 / 255, 8 / 255]

    for epoch in range(1, EPOCHS + 1):
        current_eps = eps_schedule[epoch - 1]
        train_loss, tr_clean_acc, tr_adv_acc = train_one_epoch_adversarial(
            model, train_loader, criterion, optimizer, device, eps=current_eps
        )
        val_loss, val_clean_acc, val_adv_acc = validate_robust(
            model, val_loader, criterion, device, eps=TARGET_EPS
        )

        robust_score = 0.5 * (val_clean_acc + val_adv_acc)
        print(
            f"Epoch [{epoch}/{EPOCHS}] (train_eps={current_eps*255:.0f}/255) | Loss: {train_loss:.4f} | "
            f"Train Clean/Adv: {tr_clean_acc:.4f}/{tr_adv_acc:.4f} | "
            f"Val Clean/Adv (8/255): {val_clean_acc:.4f}/{val_adv_acc:.4f}"
        )

        if epoch >= 4 and robust_score > best_robust_score:
            best_robust_score = robust_score
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"--> Saved new robust model (Val Clean: {val_clean_acc:.4f}, Val Adv: {val_adv_acc:.4f})")


if __name__ == "__main__":
    main()