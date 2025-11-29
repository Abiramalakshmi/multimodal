import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from sklearn.metrics import accuracy_score
from PIL import Image
from multiprocessing import freeze_support
from tqdm import tqdm

# -----------------------------
# Dataset definition
# -----------------------------
class FrameDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.transform = transform

        for cls in self.classes:
            cls_dir = os.path.join(root_dir, cls)
            for fname in os.listdir(cls_dir):
                if fname.endswith(".jpg") or fname.endswith(".png"):
                    self.samples.append((os.path.join(cls_dir, fname), self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# -----------------------------
# Training & validation functions
# -----------------------------
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, total_preds, total_labels = 0, [], []
    progress_bar = tqdm(loader, desc="Training", unit="batch")

    for batch_idx, (xb, yb) in enumerate(progress_bar):
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_preds.extend(torch.argmax(preds, 1).cpu().numpy())
        total_labels.extend(yb.cpu().numpy())
        progress_bar.set_postfix({"Batch Loss": f"{loss.item():.4f}"})

    acc = accuracy_score(total_labels, total_preds)
    return total_loss / len(loader), acc


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, total_preds, total_labels = 0, [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)
            loss = criterion(preds, yb)
            total_loss += loss.item()
            total_preds.extend(torch.argmax(preds, 1).cpu().numpy())
            total_labels.extend(yb.cpu().numpy())
    acc = accuracy_score(total_labels, total_preds)
    return total_loss / len(loader), acc


# -----------------------------
# Main training logic
# -----------------------------
if __name__ == "__main__":
    freeze_support()  # Prevents multiprocessing crash on Windows

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to dataset_frames folder")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", type=str, default="models/resnet18_best.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # -----------------------------
    # TRANSFORMS
    # -----------------------------
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # -----------------------------
    # Dataset + Sampler
    # -----------------------------
    train_path = os.path.join(args.data, "train")
    val_path = os.path.join(args.data, "val")

    train_dataset = FrameDataset(train_path, transform)
    val_dataset = FrameDataset(val_path, transform)

    # Compute class balance weights
    class_counts = [len(os.listdir(os.path.join(train_path, cls))) for cls in ['fight', 'non_fight']]
    class_weights = [1.0 / c for c in class_counts]
    sample_weights = [class_weights[label] for _, label in train_dataset.samples]

    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch, shuffle=False, num_workers=0)

    # -----------------------------
    # Model setup
    # -----------------------------
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # -----------------------------
    # Training loop
    # -----------------------------
    best_acc = 0
    print("Starting training loop...")
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        print(f"Epoch [{epoch+1}/{args.epochs}] | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            torch.save(model.state_dict(), args.out)
            print(f"Saved new best model with accuracy: {best_acc:.4f}")

    print("🎯 Training complete. Best Accuracy:", best_acc)
