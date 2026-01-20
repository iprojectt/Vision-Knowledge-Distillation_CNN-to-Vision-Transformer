import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.amp import GradScaler, autocast
import timm
from tqdm import tqdm
import wandb
import os
import shutil

# Initialize wandb
wandb.init(project="cv-project", name="vit_16-imagenet", config={
    "epochs": 40,
    "batch_size": 128,
    "lr": 3e-4,
    "model": "vit_base_patch16_224"
})
    
# 1. Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = wandb.config.batch_size
num_epochs = wandb.config.epochs
learning_rate = wandb.config.lr

# 2. Transforms
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

transform_val = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

# Prepare val folder structure (if needed)
data_dir = "tiny-imagenet-200"
val_dir = os.path.join(data_dir, "val")
val_images_dir = os.path.join(val_dir, "images")
val_labels = os.path.join(val_dir, "val_annotations.txt")

if os.path.exists(val_labels):  # Avoid repeating every run
    with open(val_labels, "r") as f:
        val_data = f.readlines()
    val_dict = {}
    for line in val_data:
        filename, class_id = line.split("\t")[:2]
        val_dict[filename] = class_id
        class_dir = os.path.join(val_images_dir, class_id)
        os.makedirs(class_dir, exist_ok=True)
    for filename, class_id in val_dict.items():
        src_path = os.path.join(val_images_dir, filename)
        dest_path = os.path.join(val_images_dir, class_id, filename)
        if os.path.exists(src_path):
            shutil.move(src_path, dest_path)

# 3. Load datasets
train_dataset = datasets.ImageFolder(root=os.path.join(data_dir, "train"), transform=transform_train)
val_dataset = datasets.ImageFolder(root=val_images_dir, transform=transform_val)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

# 4. Model
model = timm.create_model(wandb.config.model, pretrained=False, num_classes=200)
model = model.to(device)

# 5. Loss & Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
scaler = GradScaler()

# 6. Accuracy helper
def top_k_accuracy(output, target, k=5):
    _, pred = output.topk(k, 1, True, True)
    correct = pred.eq(target.view(-1, 1).expand_as(pred))
    return correct[:, :k].float().sum().item()

# 7. Training and Validation
def train_vit(model, train_loader, val_loader, optimizer, criterion, device, num_epochs):
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        top1_correct = 0
        top5_correct = 0
        total = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with autocast(device_type="cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            top1_correct += predicted.eq(labels).sum().item()
            top5_correct += top_k_accuracy(outputs, labels, k=5)

            loop.set_postfix(loss=loss.item(), acc=100.*top1_correct/total)

        epoch_loss = running_loss / total
        top1_acc = 100. * top1_correct / total
        top5_acc = 100. * top5_correct / total

        print(f"Train Loss: {epoch_loss:.4f}, Top-1 Acc: {top1_acc:.2f}%, Top-5 Acc: {top5_acc:.2f}%")

        wandb.log({
            "train/loss": epoch_loss,
            "train/top1_acc": top1_acc,
            "train/top5_acc": top5_acc,
            "epoch": epoch + 1
        })

        validate_vit(model, val_loader, criterion, device, epoch + 1)

def validate_vit(model, val_loader, criterion, device, epoch):
    model.eval()
    total = 0
    top1_correct = 0
    top5_correct = 0
    loss_sum = 0.0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss_sum += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            top1_correct += predicted.eq(labels).sum().item()
            top5_correct += top_k_accuracy(outputs, labels, k=5)

    val_loss = loss_sum / total
    val_top1_acc = 100. * top1_correct / total
    val_top5_acc = 100. * top5_correct / total

    print(f"Validation Loss: {val_loss:.4f}, Top-1 Acc: {val_top1_acc:.2f}%, Top-5 Acc: {val_top5_acc:.2f}%")

    wandb.log({
        "val/loss": val_loss,
        "val/top1_acc": val_top1_acc,
        "val/top5_acc": val_top5_acc,
        "epoch": epoch
    })

# 8. Run training
train_vit(model, train_loader, val_loader, optimizer, criterion, device, num_epochs)
