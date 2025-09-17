import glob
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
train_transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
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
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1)   # no Sigmoid here!
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x   # raw logits


model = SimpleCNN()
model.to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

def train(model, optimizer, num_epochs=10):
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

        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Loss train: {out_dict['train_loss'][-1]:.3f} test: {out_dict['test_loss'][-1]:.3f} | "
              f"Acc train: {out_dict['train_acc'][-1]*100:.1f}% test: {out_dict['test_acc'][-1]*100:.1f}%")

    return out_dict


out_dict = train(model, optimizer, num_epochs=10)
_utils.iteration_dir.joinpath('out_dict.pkl').write_bytes(pickle.dumps(out_dict))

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

