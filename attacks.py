import torch
import torch.nn as nn

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_norm_bounds(device):
    """Returns per-channel min, max, and std tensors in ImageNet-normalized space."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    lower_bound = (0.0 - mean) / std
    upper_bound = (1.0 - mean) / std
    return lower_bound, upper_bound, std


def fgsm_attack(model, images, labels, eps=8 / 255):
    """
    Fast Gradient Sign Method (FGSM) - Lecture 9, Slide 30.
    Single step to the corner of the L_inf epsilon-ball.
    """
    lower_bound, upper_bound, std = get_norm_bounds(images.device)
    eps_norm = eps / std  # Scale pixel-space epsilon to normalized space

    adv_images = images.clone().detach().requires_grad_(True)
    criterion = nn.BCEWithLogitsLoss()

    outputs = model(adv_images)
    loss = criterion(outputs, labels)

    model.zero_grad()
    loss.backward()

    # delta* = eps * sign(grad_x L)
    perturbation = eps_norm * adv_images.grad.sign()
    adv_images = adv_images + perturbation

    # Project back into valid [0, 1] image range
    adv_images = torch.max(torch.min(adv_images, upper_bound), lower_bound)
    return adv_images.detach()


def ifgsm_attack(model, images, labels, eps=8 / 255, alpha=2 / 255, steps=10):
    """
    Iterated FGSM (I-FGSM / PGD) - Lecture 9, Slide 32.
    Iteratively follows sign of gradient and clips perturbation to [-eps, eps].
    """
    lower_bound, upper_bound, std = get_norm_bounds(images.device)
    eps_norm = eps / std
    alpha_norm = alpha / std

    # Initialize perturbation delta = 0
    delta = torch.zeros_like(images, requires_grad=True)
    criterion = nn.BCEWithLogitsLoss()

    for _ in range(steps):
        adv_images = images + delta
        outputs = model(adv_images)
        loss = criterion(outputs, labels)

        loss.backward()

        with torch.no_grad():
            # Step 5: delta <- delta + alpha * sign(grad)
            delta.data = delta.data + alpha_norm * delta.grad.sign()
            # Step 6: Project onto L_inf ball [-eps, eps]
            delta.data = torch.max(torch.min(delta.data, eps_norm), -eps_norm)
            # Ensure x + delta stays within valid pixel range [0, 1]
            delta.data = torch.max(
                torch.min(images + delta.data, upper_bound), lower_bound
            ) - images

        delta.grad.zero_()

    return (images + delta).detach()


def targeted_ifgsm_attack(model, images, labels, eps=8 / 255, alpha=2 / 255, steps=10):
    """
    Targeted Evasion Attack - Lecture 9, Slide 33.
    For binary classification (0=fake, 1=real), flips target label to (1 - labels)
    and minimizes loss toward that wrong class.
    """
    lower_bound, upper_bound, std = get_norm_bounds(images.device)
    eps_norm = eps / std
    alpha_norm = alpha / std

    # Target the opposite class (Fake -> Real, Real -> Fake)
    target_labels = 1.0 - labels

    delta = torch.zeros_like(images, requires_grad=True)
    criterion = nn.BCEWithLogitsLoss()

    for _ in range(steps):
        adv_images = images + delta
        outputs = model(adv_images)
        # Minimize loss with respect to the WRONG target label
        loss = criterion(outputs, target_labels)

        loss.backward()

        with torch.no_grad():
            # Gradient DESCENT toward target class
            delta.data = delta.data - alpha_norm * delta.grad.sign()
            delta.data = torch.max(torch.min(delta.data, eps_norm), -eps_norm)
            delta.data = torch.max(
                torch.min(images + delta.data, upper_bound), lower_bound
            ) - images

        delta.grad.zero_()

    return (images + delta).detach()