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
# Global flag for interrupt handling
interrupted = False

def signal_handler(signum, frame):
    global interrupted
    print("\n\nInterrupt received! Finishing current epoch and then stopping...")
    interrupted = True

# Set up signal handler for Ctrl+C
signal.signal(signal.SIGINT, signal_handler)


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

# Reproducibility
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

# Device selection
if args.device == "cpu":
    device = torch.device("cpu")
elif args.device == "cuda":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Utils and iteration directory
_utils = Utils(Path(__file__).resolve(), Path(args.iteration_dir) if args.iteration_dir else None)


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

batch_size = args.batch_size
trainset = Hotdog_NotHotdog(train=True, transform=train_transform, data_path=args.data_path)
train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=args.num_workers)
testset = Hotdog_NotHotdog(train=False, transform=test_transform, data_path=args.data_path)
test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=args.num_workers)


class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),  # 3x128x128 → 16x128x128
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # → 16x64x64

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),  # → 32x64x64
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # → 32x32x32

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),  # → 64x32x32
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # → 64x16x16

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),  # → 128x16x16
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # → 128x8x8
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),   # keep dropout only here
            nn.Linear(256, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x





model = SimpleCNN()
model.to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,             # higher than Adam (SGD needs bigger lr)
    momentum=0.9,
    weight_decay=5e-4    # same as our best Adam run
)

# Scheduler: Reduce LR on plateau (already in your loop)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=3
)


# Create configuration dictionary by extracting from actual code objects
config_dict = {
    'model': {
        'class_name': model.__class__.__name__,
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'architecture': str(model),
        'state_dict_keys': list(model.state_dict().keys())
    },
    'optimizer': {
        'class_name': optimizer.__class__.__name__,
        'state_dict': optimizer.state_dict(),
    },
    'criterion': {
        'class_name': criterion.__class__.__name__,
        'parameters': {k: v for k, v in criterion.__dict__.items() if not k.startswith('_')}
    },
    'training_config': {
        'batch_size': batch_size,
        'image_size': size,
        'device': str(device),
        'num_epochs': args.epochs  # From CLI args
    },
    'data_config': {
        'data_path': args.data_path,
        'train_dataset_size': len(trainset),
        'test_dataset_size': len(testset),
        'train_transforms': str(train_transform),
        'test_transforms': str(test_transform),
        'num_workers': args.num_workers
    }
}

# Save configuration dictionary before training

def make_json_serializable(obj):
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    if isinstance(obj, torch.nn.Parameter):
        return obj.detach().cpu().tolist()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

_utils.iteration_dir.joinpath('config_dict.json').write_text(
    json.dumps(config_dict, default=make_json_serializable, indent=2)
)



def save_checkpoint(model, optimizer, scheduler, epoch, out_dict, checkpoint_path):
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'epoch': epoch,
        'out_dict': out_dict
    }
    torch.save(checkpoint, checkpoint_path)

def load_checkpoint(model, optimizer, scheduler, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    epoch = checkpoint['epoch']
    out_dict = checkpoint['out_dict']
    return model, optimizer, scheduler, epoch, out_dict


def train(model, optimizer, scheduler, num_epochs=10, start_epoch=0, out_dict=None):
    global interrupted
    if out_dict is None:
        out_dict = {'train_acc': [], 'test_acc': [], 'train_loss': [], 'test_loss': []}

    for epoch in tqdm(range(start_epoch, num_epochs), unit='epoch'):
        # Check for interrupt at the beginning of each epoch
        if interrupted:
            print(f"\nTraining interrupted at epoch {epoch + 1}")
            break
            
        model.train()
        train_correct = 0
        train_loss = []

        for data, target in train_loader:
            # Check for interrupt during training batches
            if interrupted:
                print(f"\nTraining interrupted during epoch {epoch + 1}")
                break
                
            data, target = data.to(device), target.to(device).float()

            optimizer.zero_grad()
            output = model(data).squeeze()

            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            train_loss.append(loss.item())
            predicted = (torch.sigmoid(output) > 0.5).long()
            train_correct += (predicted == target.long()).sum().item()

        # Skip evaluation if interrupted during training
        if interrupted:
            break

        # evaluation
        model.eval()
        test_loss = []
        test_correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device).float()
                output = model(data).squeeze()
                loss = criterion(output, target)
                test_loss.append(loss.item())
                predicted = (torch.sigmoid(output) > 0.5).long()
                test_correct += (predicted == target.long()).sum().item()

        out_dict['train_acc'].append(train_correct / len(trainset))
        out_dict['test_acc'].append(test_correct / len(testset))
        out_dict['train_loss'].append(np.mean(train_loss))
        out_dict['test_loss'].append(np.mean(test_loss))

        # step the scheduler with latest test loss
        scheduler.step(out_dict['test_loss'][-1])

        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Loss train: {out_dict['train_loss'][-1]:.3f} test: {out_dict['test_loss'][-1]:.3f} | "
              f"Acc train: {out_dict['train_acc'][-1]*100:.1f}% test: {out_dict['test_acc'][-1]*100:.1f}% | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Save checkpoint every N epochs (configurable)
        if (epoch + 1) % args.checkpoint_interval == 0:
            checkpoint_path = _utils.iteration_dir.joinpath(f'checkpoint_epoch_{epoch+1}.pth')
            save_checkpoint(model, optimizer, scheduler, epoch+1, out_dict, checkpoint_path)

    # Save checkpoint if interrupted
    if interrupted:
        print("Saving checkpoint due to interrupt...")
        checkpoint_path = _utils.iteration_dir.joinpath(f'checkpoint_interrupted_epoch_{epoch+1}.pth')
        save_checkpoint(model, optimizer, scheduler, epoch+1, out_dict, checkpoint_path)

    return out_dict

# --- Check for existing checkpoint and load if available ---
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

num_epochs = args.epochs
out_dict = train(model, optimizer, scheduler, num_epochs=num_epochs, start_epoch=start_epoch, out_dict=out_dict)

# Continue with normal execution (save results, create plots, etc.)
_utils.iteration_dir.joinpath('out_dict.pkl').write_bytes(pickle.dumps(out_dict))

# Save model state and others to continue training later
torch.save(model.state_dict(), _utils.iteration_dir.joinpath('model_state.pth'))
torch.save(optimizer.state_dict(), _utils.iteration_dir.joinpath('optimizer_state.pth'))
torch.save(scheduler.state_dict(), _utils.iteration_dir.joinpath('scheduler_state.pth'))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

epochs = range(1, len(out_dict['train_loss']) + 1)

ax1.plot(epochs, out_dict['train_loss'], 'b-', label='Train Loss')
ax1.plot(epochs, out_dict['test_loss'], 'r-', label='Test Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training and Test Loss')
ax1.legend()
ax1.grid(True)

ax2.plot(epochs, [acc * 100 for acc in out_dict['train_acc']], 'b-', label='Train Accuracy')
ax2.plot(epochs, [acc * 100 for acc in out_dict['test_acc']], 'r-', label='Test Accuracy')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Training and Test Accuracy')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig(_utils.iteration_dir.joinpath('plot.png'))
plt.show()
