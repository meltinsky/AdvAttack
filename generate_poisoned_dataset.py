import os
import torch
from torchvision import datasets, transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from tqdm import tqdm

from AdvAttack.base_main import build_resnet_detector
from AdvAttack.attacks import fgsm_attack, ifgsm_attack, targeted_ifgsm_attack, IMAGENET_MEAN, IMAGENET_STD


def denormalize(tensor):
    """Converts normalized tensor back to [0, 1] range for saving as PNG."""
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(1, 3, 1, 1)
    return torch.clamp(tensor * std + mean, 0.0, 1.0)


def generate_dataset(
    model_path="checkpoints/best_resnet_deepfake.pth",
    source_dir="./data/archive/rvf10k",
    output_dir="./data/poisoned_rvf10k",
    split="valid",
    eps=8 / 255,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load baseline trained model
    model = build_resnet_detector(pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Deterministic transform (no random flips/jitter when crafting dataset)
    eval_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    dataset = datasets.ImageFolder(
        root=os.path.join(source_dir, split), transform=eval_transforms
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)

    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}
    for cls_name in idx_to_class.values():
        os.makedirs(os.path.join(output_dir, split, cls_name), exist_ok=True)

    clean_correct = 0
    adv_correct = 0
    total = 0
    img_counter = 0

    attack_names = ["fgsm", "ifgsm", "targeted_ifgsm"]

    for batch_idx, (images, labels) in enumerate(tqdm(loader, desc=f"Attacking {split}")):
        images = images.to(device)
        labels_float = labels.float().unsqueeze(1).to(device)

        # 1. Check Clean Accuracy
        with torch.no_grad():
            clean_preds = (torch.sigmoid(model(images)) >= 0.5).float()
            clean_correct += (clean_preds == labels_float).sum().item()

        # 2. Rotate through the 3 attack types across batches
        attack_type = attack_names[batch_idx % len(attack_names)]
        if attack_type == "fgsm":
            adv_images = fgsm_attack(model, images, labels_float, eps=eps)
        elif attack_type == "ifgsm":
            adv_images = ifgsm_attack(model, images, labels_float, eps=eps, alpha=2/255, steps=10)
        else:
            adv_images = targeted_ifgsm_attack(model, images, labels_float, eps=eps, alpha=2/255, steps=10)

        # 3. Check Adversarial Accuracy
        with torch.no_grad():
            adv_preds = (torch.sigmoid(model(adv_images)) >= 0.5).float()
            adv_correct += (adv_preds == labels_float).sum().item()

        total += labels.size(0)

        # 4. Save perturbed images as PNG (lossless, so JPEG compression doesn't destroy noise)
        save_tensors = denormalize(adv_images)
        for i in range(save_tensors.size(0)):
            cls_name = idx_to_class[labels[i].item()]
            filename = f"{img_counter:05d}_{attack_type}.png"
            save_path = os.path.join(output_dir, split, cls_name, filename)
            save_image(save_tensors[i], save_path)
            img_counter += 1

    print(f"\n--- Results on {split} (eps={eps:.4f}) ---")
    print(f"Clean Accuracy:       {clean_correct / total:.4f}")
    print(f"Adversarial Accuracy: {adv_correct / total:.4f}")
    print(f"Saved {img_counter} poisoned images to {os.path.join(output_dir, split)}")


if __name__ == "__main__":
    # Generate poisoned validation set first to benchmark vulnerability
    generate_dataset(split="valid", eps=8 / 255)
    # Uncomment below if you also want a static poisoned training folder:
    # generate_dataset(split="train", eps=8 / 255)