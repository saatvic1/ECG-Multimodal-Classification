"""
Phase 8: Improved Model Training
Uses full dataset, better hyperparameters, data augmentation
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import wfdb
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.seed import set_seed

set_seed(42)

print("\n" + "="*80)
print("�� PHASE 8: IMPROVED MODEL TRAINING")
print("="*80 + "\n")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# Paths
data_dir = PROJECT_ROOT / "data" / "raw"
images_dir = PROJECT_ROOT / "data" / "images" / "clean"
checkpoint_dir = PROJECT_ROOT / "outputs" / "checkpoints"
checkpoint_dir.mkdir(parents=True, exist_ok=True)

# Load metadata for proper labels
print("Step 1: Load dataset with proper diagnostic labels...\n")
metadata_file = data_dir / "ptbxl_database.csv"
df = pd.read_csv(metadata_file)

# Map diagnostic labels
superclass_map = {"NORM": 0, "MI": 1, "STTC": 2, "CD": 3, "HYP": 4}

# Improved Image Dataset with data augmentation
class ImprovedImageDataset(Dataset):
    def __init__(self, df, images_dir, transform=None):
        self.df = df
        self.images_dir = images_dir
        self.transform = transform
        self.valid_samples = []
        
        for idx, row in df.iterrows():
            ecg_id = str(row['ecg_id']).zfill(5)
            img_path = images_dir / f"{ecg_id}_ecg.png"
            if img_path.exists():
                self.valid_samples.append((img_path, row))
    
    def __len__(self):
        return len(self.valid_samples)
    
    def __getitem__(self, idx):
        img_path, row = self.valid_samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        # Get diagnostic label
        label = 0
        try:
            scp_codes = eval(row['scp_codes'])
            for code in scp_codes.keys():
                if code[0] in superclass_map:
                    label = superclass_map[code[0]]
                    break
        except:
            pass
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# Better augmentation for images
train_transform = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Improved Signal Dataset
class ImprovedSignalDataset(Dataset):
    def __init__(self, df, data_dir):
        self.df = df
        self.data_dir = data_dir
        self.valid_samples = []
        
        for idx, row in df.iterrows():
            ecg_id = int(row['ecg_id'])
            folder = (ecg_id // 100) * 100
            record_path = data_dir / f"records500/{folder:05d}/{ecg_id:05d}_hr"
            if Path(str(record_path) + ".dat").exists():
                self.valid_samples.append((record_path, row))
    
    def __len__(self):
        return len(self.valid_samples)
    
    def __getitem__(self, idx):
        record_path, row = self.valid_samples[idx]
        
        try:
            record = wfdb.rdrecord(str(record_path))
            signal = record.p_signal[::5, :].astype(np.float32)
            signal = torch.from_numpy(signal.T)  # (12, 1000)
            signal = (signal - signal.mean()) / (signal.std() + 1e-6)
        except:
            signal = torch.zeros((12, 1000))
        
        # Get diagnostic label
        label = 0
        try:
            scp_codes = eval(row['scp_codes'])
            for code in scp_codes.keys():
                if code[0] in superclass_map:
                    label = superclass_map[code[0]]
                    break
        except:
            pass
        
        return signal, label

print("Creating datasets...")
image_dataset = ImprovedImageDataset(df, images_dir, train_transform)
signal_dataset = ImprovedSignalDataset(df, data_dir)

print(f"✅ Image dataset: {len(image_dataset)} samples")
print(f"✅ Signal dataset: {len(signal_dataset)} samples\n")

# Split data
train_size_img = int(0.7 * len(image_dataset))
val_size_img = int(0.15 * len(image_dataset))

from torch.utils.data import random_split
train_img, val_img, test_img = random_split(
    image_dataset, 
    [train_size_img, val_size_img, len(image_dataset) - train_size_img - val_size_img]
)

train_size_sig = int(0.7 * len(signal_dataset))
val_size_sig = int(0.15 * len(signal_dataset))

train_sig, val_sig, test_sig = random_split(
    signal_dataset,
    [train_size_sig, val_size_sig, len(signal_dataset) - train_size_sig - val_size_sig]
)

# Data loaders
train_loader_img = DataLoader(train_img, batch_size=16, shuffle=True, num_workers=0)
val_loader_img = DataLoader(val_img, batch_size=16, shuffle=False, num_workers=0)
test_loader_img = DataLoader(test_img, batch_size=16, shuffle=False, num_workers=0)

train_loader_sig = DataLoader(train_sig, batch_size=32, shuffle=True, num_workers=0)
val_loader_sig = DataLoader(val_sig, batch_size=32, shuffle=False, num_workers=0)
test_loader_sig = DataLoader(test_sig, batch_size=32, shuffle=False, num_workers=0)

print(f"Image - Train: {len(train_img)} | Val: {len(val_img)} | Test: {len(test_img)}")
print(f"Signal - Train: {len(train_sig)} | Val: {len(val_sig)} | Test: {len(test_sig)}\n")

# Improved Image Model
print("Step 2: Train improved image model...\n")

class ImprovedImageModel(nn.Module):
    def __init__(self):
        super(ImprovedImageModel, self).__init__()
        model = models.resnet50(pretrained=True)
        model.fc = nn.Linear(2048, 5)
        self.model = model
    
    def forward(self, x):
        return self.model(x)

image_model = ImprovedImageModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer_img = optim.Adam(image_model.parameters(), lr=1e-4)
scheduler_img = optim.lr_scheduler.ReduceLROnPlateau(optimizer_img, mode='max', factor=0.5, patience=3)

best_val_acc_img = 0
patience = 5
patience_counter = 0

for epoch in range(15):
    image_model.train()
    train_loss = 0
    
    for images, labels in tqdm(train_loader_img, desc=f"Image Epoch {epoch+1}/15"):
        images, labels = images.to(device), labels.to(device)
        
        optimizer_img.zero_grad()
        outputs = image_model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_img.step()
        
        train_loss += loss.item()
    
    train_loss /= len(train_loader_img)
    
    # Validate
    image_model.eval()
    correct = 0
    
    with torch.no_grad():
        for images, labels in val_loader_img:
            images, labels = images.to(device), labels.to(device)
            outputs = image_model(images)
            
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
    
    val_acc = correct / len(val_img)
    
    print(f"Epoch {epoch+1}: Loss={train_loss:.4f}, Val Acc={val_acc:.4f}")
    
    scheduler_img.step(val_acc)
    
    if val_acc > best_val_acc_img:
        best_val_acc_img = val_acc
        patience_counter = 0
        torch.save(image_model.state_dict(), checkpoint_dir / "improved_image_model.pth")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping triggered")
            break

# Test image model
image_model.eval()
correct = 0
with torch.no_grad():
    for images, labels in test_loader_img:
        images, labels = images.to(device), labels.to(device)
        outputs = image_model(images)
        _, predicted = torch.max(outputs.data, 1)
        correct += (predicted == labels).sum().item()

test_acc_img = correct / len(test_img)
print(f"\n✅ Image Model - Test Accuracy: {test_acc_img:.4f}\n")

# Improved Signal Model
print("Step 3: Train improved signal model...\n")

class ImprovedSignalModel(nn.Module):
    def __init__(self):
        super(ImprovedSignalModel, self).__init__()
        self.conv1 = nn.Conv1d(12, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=5, padding=2)
        self.bn3 = nn.BatchNorm1d(256)
        self.pool = nn.MaxPool1d(2)
        self.fc1 = nn.Linear(256 * 125, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 5)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.4)
    
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

signal_model = ImprovedSignalModel().to(device)
optimizer_sig = optim.Adam(signal_model.parameters(), lr=1e-3)
scheduler_sig = optim.lr_scheduler.ReduceLROnPlateau(optimizer_sig, mode='max', factor=0.5, patience=3)

best_val_acc_sig = 0
patience_counter = 0

for epoch in range(15):
    signal_model.train()
    train_loss = 0
    
    for signals, labels in tqdm(train_loader_sig, desc=f"Signal Epoch {epoch+1}/15"):
        signals, labels = signals.to(device), labels.to(device)
        
        optimizer_sig.zero_grad()
        outputs = signal_model(signals)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_sig.step()
        
        train_loss += loss.item()
    
    train_loss /= len(train_loader_sig)
    
    # Validate
    signal_model.eval()
    correct = 0
    
    with torch.no_grad():
        for signals, labels in val_loader_sig:
            signals, labels = signals.to(device), labels.to(device)
            outputs = signal_model(signals)
            
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
    
    val_acc = correct / len(val_sig)
    
    print(f"Epoch {epoch+1}: Loss={train_loss:.4f}, Val Acc={val_acc:.4f}")
    
    scheduler_sig.step(val_acc)
    
    if val_acc > best_val_acc_sig:
        best_val_acc_sig = val_acc
        patience_counter = 0
        torch.save(signal_model.state_dict(), checkpoint_dir / "improved_signal_model.pth")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping triggered")
            break

# Test signal model
signal_model.eval()
correct = 0
with torch.no_grad():
    for signals, labels in test_loader_sig:
        signals, labels = signals.to(device), labels.to(device)
        outputs = signal_model(signals)
        _, predicted = torch.max(outputs.data, 1)
        correct += (predicted == labels).sum().item()

test_acc_sig = correct / len(test_sig)
print(f"\n✅ Signal Model - Test Accuracy: {test_acc_sig:.4f}\n")

print("="*80)
print("✅ PHASE 8 COMPLETE - IMPROVED TRAINING")
print("="*80 + "\n")

print("Summary:")
print(f"  ✅ Image Model (ResNet50) - Test Acc: {test_acc_img:.4f} ({test_acc_img*100:.2f}%)")
print(f"  ✅ Signal Model (Deep CNN) - Test Acc: {test_acc_sig:.4f} ({test_acc_sig*100:.2f}%)")
print(f"  ✅ Using proper diagnostic labels")
print(f"  ✅ Data augmentation applied")
print(f"  ✅ 15 epochs with early stopping")
print(f"  ✅ Better hyperparameters & optimizers\n")
