# ===== Saliency & SmoothGrad for hotdog images =====
import os
from pathlib import Path
import torch
import matplotlib.pyplot as plt
import numpy as np
import PIL.Image as Image
import argparse
import glob
import json
import os
import pickle
import random
import signal
from pathlib import Path

import PIL.Image as Image
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from _utils import Utils
import torchvision.models as models

# Parse CLI arguments for generalization
parser = argparse.ArgumentParser(description="Train a simple CNN for Hotdog vs Not Hotdog.")
parser.add_argument("--data-path", type=str, default="./hotdog_nothotdog")
parser.add_argument("--image-size", type=int, default=128)
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--weight-decay", type=float, default=1e-4)
parser.add_argument("--num-workers", type=int, default=0)
parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--iteration-dir", type=str, default=None, help="Existing iteration directory to use; if not set, a new timestamped dir is created.")
parser.add_argument("--checkpoint-interval", type=int, default=5)
args = parser.parse_args()

_utils = Utils(Path(__file__).resolve(), Path(args.iteration_dir) if args.iteration_dir else None)
# Device selection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class HotdogResNet18(nn.Module):
    def __init__(self, pretrained=True):
        super(HotdogResNet18, self).__init__()
        self.base = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        # Replace final fully connected layer
        in_features = self.base.fc.in_features
        self.base.fc = nn.Linear(in_features, 1)  # binary classification

    def forward(self, x):
        return self.base(x)


def load_checkpoint(model, optimizer, scheduler, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    epoch = checkpoint['epoch']
    out_dict = checkpoint['out_dict']
    return model, optimizer, scheduler, epoch, out_dict


model = HotdogResNet18()
model.to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-4,  # smaller lr since pretrained
    weight_decay=1e-4
)

# Scheduler: Reduce LR on plateau (already in your loop)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=3
)

latest_checkpoint = None
checkpoint_epochs = []
for file in _utils.iteration_dir.glob('checkpoint_epoch_*.pth'):
    try:
        epoch_num = int(file.stem.split('_')[-1])
        checkpoint_epochs.append((epoch_num, file))
    except Exception:
        continue
if checkpoint_epochs:
    latest_epoch, latest_checkpoint = max(checkpoint_epochs, key=lambda x: x[0])

start_epoch = 0
out_dict = None
if latest_checkpoint is not None:
    print(f"Loading checkpoint from {latest_checkpoint}")
    model, optimizer, scheduler, start_epoch, out_dict = load_checkpoint(model, optimizer, scheduler, latest_checkpoint)
else:
    print("No checkpoint found, starting from scratch.")

model.eval()

saliency_dir = _utils.iteration_dir.joinpath("saliency")
saliency_dir.mkdir(exist_ok=True, parents=True)


def _to_numpy(img_tensor):
    # img: (3, H, W) in [0,1]
    img = img_tensor.detach().cpu().numpy()
    img = np.transpose(img, (1, 2, 0))  # HWC
    img = np.clip(img, 0.0, 1.0)
    return img


@torch.no_grad()
def _predict_logits(batch):
    out = model(batch).squeeze(-1)  # shape (B,)
    return out


def compute_vanilla_saliency(x_single, positive_class=True):
    """
    x_single: tensor (1, 3, H, W) in [0,1], requires_grad will be set.
    positive_class=True → gradient of hotdog logit.
    Returns saliency map (H, W) in [0,1].
    """
    x = x_single.clone().to(device)
    x.requires_grad_(True)
    model.zero_grad()

    logits = model(x).squeeze()  # scalar for batch size 1 (or tensor length 1)
    score = logits if positive_class else -logits
    score.backward()

    grad = x.grad.detach()  # (1, 3, H, W)
    sal = grad.abs().max(dim=1)[0].squeeze(0)  # (H, W), channel-wise max
    # normalize to [0,1]
    sal = sal - sal.min()
    if sal.max() > 0:
        sal = sal / sal.max()
    return sal.cpu().numpy()


def compute_smoothgrad(x_single, positive_class=True, n_samples=25, sigma=0.1, seed=123):
    """
    SmoothGrad: average |grad| over noisy copies of x.
    sigma is relative to pixel range (assumes x in [0,1]).
    """
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    x = x_single.clone().to(device)
    H, W = x.shape[-2:]
    accum = torch.zeros((1, H, W), device=device)

    for _ in range(n_samples):
        noise = torch.normal(
            mean=0.0, std=sigma, size=x.shape, generator=rng, device=device
        )
        x_noisy = torch.clamp(x + noise, 0.0, 1.0)
        x_noisy.requires_grad_(True)
        model.zero_grad()

        logits = model(x_noisy).squeeze()
        score = logits if positive_class else -logits
        score.backward()

        grad = x_noisy.grad.detach().abs().max(dim=1, keepdim=True)[0]  # (1,1,H,W)
        accum += grad.squeeze(1)  # (1,H,W)

    sal = (accum / n_samples).squeeze(0)
    sal = sal - sal.min()
    if sal.max() > 0:
        sal = sal / sal.max()
    return sal.cpu().numpy()


def show_and_save(original_img, saliency_map, title, out_path):
    plt.figure(figsize=(8, 3))
    # Original
    plt.subplot(1, 3, 1)
    plt.imshow(original_img)
    plt.axis('off')
    plt.title('Original')

    # Saliency (grayscale)
    plt.subplot(1, 3, 2)
    plt.imshow(saliency_map, cmap='gray')
    plt.axis('off')
    plt.title('Saliency')

    # Overlay
    plt.subplot(1, 3, 3)
    # simple overlay: normalize and multiply (or use alpha)
    overlay = (0.6 * original_img + 0.4 * saliency_map[..., None]).clip(0, 1)
    plt.imshow(overlay)
    plt.axis('off')
    plt.title('Overlay')

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# ---- Pick N hotdog samples from the test set ----

size = args.image_size
train_transform = transforms.Compose([
    transforms.Resize((size, size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.RandomResizedCrop(size, scale=(0.8, 1.0)),
    transforms.ToTensor()
])

test_transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])


class Hotdog_NotHotdog(torch.utils.data.Dataset):
    def __init__(self, train, transform, data_path='./hotdog_nothotdog'):
        'Initialization'
        self.transform = transform
        data_path = os.path.join(data_path, 'train' if train else 'test')
        image_classes = [os.path.split(d)[1] for d in glob.glob(data_path + '/*') if os.path.isdir(d)]
        image_classes.sort()
        self.name_to_label = {c: id for id, c in enumerate(image_classes)}
        self.image_paths = glob.glob(data_path + '/*/*.jpg')

    def __len__(self):
        'Returns the total number of samples'
        return len(self.image_paths)

    def __getitem__(self, idx):
        'Generates one sample of data'
        image_path = self.image_paths[idx]

        image = Image.open(image_path)
        c = os.path.split(os.path.split(image_path)[0])[1]
        y = self.name_to_label[c]
        X = self.transform(image)
        return X, y


batch_size = args.batch_size
trainset = Hotdog_NotHotdog(train=True, transform=train_transform, data_path=args.data_path)
train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=args.num_workers)
testset = Hotdog_NotHotdog(train=False, transform=test_transform, data_path=args.data_path)
test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=args.num_workers)

N = 6
hotdog_indices = []
for idx, p in enumerate(testset.image_paths):
    if "hotdog" in os.path.basename(os.path.dirname(p)).lower():
        hotdog_indices.append(idx)
    if len(hotdog_indices) >= N:
        break

# If not enough found by folder name, fall back to top-N predicted hotdog logits
if len(hotdog_indices) < N:
    # Build a small loader without shuffling
    simple_loader = DataLoader(testset, batch_size=64, shuffle=False, num_workers=args.num_workers)
    logits_all = []
    with torch.no_grad():
        for batch, _ in simple_loader:
            batch = batch.to(device)
            logits_all.append(_predict_logits(batch).cpu())
    logits_all = torch.cat(logits_all, dim=0).numpy()
    top_idx = np.argsort(-logits_all)[:N]  # highest hotdog scores
    hotdog_indices = list(top_idx)

print(f"Computing saliency for indices: {hotdog_indices}")

# ---- Compute and save maps ----
for rank, idx in enumerate(hotdog_indices):
    # Load the raw image again (for pretty visualization), but use test_transform for tensor
    raw_path = testset.image_paths[idx]
    raw_img = Image.open(raw_path).convert('RGB')
    x_tensor, y = testset[idx]  # already test_transform applied: (3,H,W), label in {0,1}

    x_single = x_tensor.unsqueeze(0).to(device)  # (1,3,H,W)
    orig_np = _to_numpy(x_tensor)

    # Vanilla saliency (positive = hotdog)
    sal_vanilla = compute_vanilla_saliency(x_single, positive_class=True)
    out_v = saliency_dir.joinpath(f"saliency_vanilla_idx{idx:04d}.png")
    show_and_save(orig_np, sal_vanilla, f"Vanilla Saliency (idx={idx})", out_v)

    # SmoothGrad
    sal_smooth = compute_smoothgrad(x_single, positive_class=True, n_samples=25, sigma=0.1, seed=rank + 1)
    out_s = saliency_dir.joinpath(f"smoothgrad_idx{idx:04d}.png")
    show_and_save(orig_np, sal_smooth, f"SmoothGrad (idx={idx})", out_s)

print(f"Saved saliency figures to: {saliency_dir}")
# ===== End saliency block =====
