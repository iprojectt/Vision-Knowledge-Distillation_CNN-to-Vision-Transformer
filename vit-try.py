import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.amp import GradScaler, autocast
from tqdm import tqdm
import wandb
import os
import shutil

# ------------------------------
# Custom ViT Implementation
# ------------------------------
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, emb_size=256):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, emb_size, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.randn(1, 1, emb_size))
        self.pos_embed = nn.Parameter(torch.randn(1, (img_size // patch_size) ** 2 + 1, emb_size))

    def forward(self, x):
        B = x.size(0)
        x = self.proj(x).flatten(2).transpose(1, 2)  # B x N x emb_size
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        return x + self.pos_embed


class MLP(nn.Module):
    def __init__(self, emb_size, mlp_ratio, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(emb_size, emb_size * mlp_ratio)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(emb_size * mlp_ratio, emb_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class EncoderBlock(nn.Module):
    def __init__(self, emb_size, heads, mlp_ratio, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_size)
        self.attn = nn.MultiheadAttention(emb_size, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(emb_size)
        self.mlp = MLP(emb_size, mlp_ratio, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


class ViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=200,
                 emb_size=256, depth=8, heads=8, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, emb_size)
        self.encoder = nn.Sequential(
            *[EncoderBlock(emb_size, heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(emb_size)
        self.head = nn.Linear(emb_size, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.encoder(x)
        x = self.norm(x)
        return self.head(x[:, 0])


# ------------------------------
# W&B Config
# ------------------------------
wandb.init(project="cv-project", name="vanilla-vit", config={
    "epochs": 40,
    "batch_size": 128,
    "lr": 3e-4,
    "model": "vanilla_vit",
    "emb_size": 256,
    "depth": 8,
    "mlp_ratio": 4,
    "heads": 8,
    "dropout": 0.1
})

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = wandb.config

# ------------------------------
# Data Transforms
# ------------------------------
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

transform_val = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# ------------------------------
# Dataset Preparation
# ------------------------------
data_dir = "tiny-imagenet-200"
val_dir = os.path.join(data_dir, "val")
val_images_dir = os.path.join(val_dir, "images")
val_labels = os.path.join(val_dir, "val_annotations.txt")

if os.path.exists(val_labels):
    with open(val_labels, "r") as f:
        val_data = f.readlines()
    val_dict = {}
    for line in val_data:
        filename, class_id = line.split("\t")[:2]
        val_dict[filename] = class_id
        os.makedirs(os.path.join(val_images_dir, class_id), exist_ok=True)
    for filename, class_id in val_dict.items():
        src = os.path.join(val_images_dir, filename)
        dst = os.path.join(val_images_dir, class_id, filename)
        if os.path.exists(src):
            shutil.move(src, dst)

train_dataset = datasets.ImageFolder(root=os.path.join(data_dir, "train"), transform=transform_train)
val_dataset = datasets.ImageFolder(root=val_images_dir, transform=transform_val)

train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=2, pin_memory=True)

# ------------------------------
# Model, Loss, Optimizer
# ------------------------------
model = ViT(
    emb_size=config.emb_size,
    depth=config.depth,
    mlp_ratio=config.mlp_ratio,
    heads=config.heads,
    dropout=config.dropout
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=config.lr)
scaler = GradScaler()

# ------------------------------
# Accuracy Helper
# ------------------------------
def top_k_accuracy(output, target, k=5):
    _, pred = output.topk(k, 1, True, True)
    correct = pred.eq(target.view(-1, 1).expand_as(pred))
    return correct[:, :k].float().sum().item()

# ------------------------------
# Training and Validation
# ------------------------------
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

# ------------------------------
# Run Training
# ------------------------------
train_vit(model, train_loader, val_loader, optimizer, criterion, device, config.epochs)
