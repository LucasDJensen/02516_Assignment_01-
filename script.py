import glob
import json
import os
import pickle
from pathlib import Path

import PIL.Image as Image
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm.notebook import tqdm

from _utils import Utils

_utils = Utils(Path(__file__).resolve())


if torch.cuda.is_available():
    print("The code will run on GPU.")
else:
    print("The code will run on CPU. Go to Edit->Notebook Settings and choose GPU as the hardware accelerator")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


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

size = 128
train_transform = transforms.Compose([
    transforms.Resize((size, size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomResizedCrop(size, scale=(0.8, 1.0)),
    transforms.ToTensor()
])

test_transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])

batch_size = 64
trainset = Hotdog_NotHotdog(train=True, transform=train_transform)
train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)
testset = Hotdog_NotHotdog(train=False, transform=test_transform)
test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=0)


class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),   # BN after conv
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),   # BN after conv
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),   # BN after conv
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),  # BN in fully connected too
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)   # no Sigmoid here!
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x   # raw logits


model = SimpleCNN()
model.to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3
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
        'num_epochs': 10  # This will be passed to train function
    },
    'data_config': {
        'train_dataset_size': len(trainset),
        'test_dataset_size': len(testset),
        'train_transforms': str(train_transform),
        'test_transforms': str(test_transform)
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



def train(model, optimizer, scheduler, num_epochs=10):
    out_dict = {'train_acc': [], 'test_acc': [], 'train_loss': [], 'test_loss': []}

    for epoch in tqdm(range(num_epochs), unit='epoch'):
        model.train()
        train_correct = 0
        train_loss = []

        for data, target in train_loader:
            data, target = data.to(device), target.to(device).float()

            optimizer.zero_grad()
            output = model(data).squeeze()

            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            train_loss.append(loss.item())
            predicted = (torch.sigmoid(output) > 0.5).long()
            train_correct += (predicted == target.long()).sum().item()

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

    return out_dict


out_dict = train(model, optimizer, scheduler, num_epochs=60)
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

