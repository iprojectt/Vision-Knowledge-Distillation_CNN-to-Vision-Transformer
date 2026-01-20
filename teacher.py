import os
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import resnet50, ResNet50_Weights
import torch.nn as nn
import torch.optim as optim
import tqdm
from tqdm import tqdm
from collections import defaultdict
import wandb
import shutil
from shutil import move


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

data_dir = os.path.expanduser("/scratch/iron_man/tiny_imagenet")

train_dir = os.path.join(data_dir, "tiny-imagenet-200", "train")
val_dir = os.path.join(data_dir, "tiny-imagenet-200", "val")
print("Validation class folders:", os.listdir(val_dir))
for folder in os.listdir(val_dir):
    class_path = os.path.join(val_dir, folder)
    if os.path.isdir(class_path):
        print(f"{folder} has {len(os.listdir(class_path))} images")



def fix_val_folder(val_dir):
    val_img_dir = os.path.join(val_dir, 'images')
    val_annot_file = os.path.join(val_dir, 'val_annotations.txt')

    # Build image -> class mapping
    label_map = defaultdict(str)
    with open(val_annot_file, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split('\t')
            label_map[parts[0]] = parts[1]

    for img, cls in label_map.items():
        img_path = os.path.join(val_img_dir, img)
        cls_dir = os.path.join(val_dir, cls)

        os.makedirs(cls_dir, exist_ok=True)

        if os.path.exists(img_path):
            move(img_path, os.path.join(cls_dir, img))
        else:
            print(f"[WARN] Missing image: {img_path}")

# Uncomment below if val folder is not fixed
fix_val_folder(val_dir)
# Fix val folder structure

val_img_dir = os.path.join(val_dir, 'images')
if os.path.exists(val_img_dir):
    shutil.rmtree(val_img_dir)
    

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x + torch.randn_like(x) * 0.01),  # add slight noise
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_dataset = ImageFolder(train_dir, transform=transform)
val_dataset = ImageFolder(val_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")




model = resnet50(weights=ResNet50_Weights.DEFAULT)

num_classes = 200
model.fc = nn.Linear(model.fc.in_features, num_classes)

model = model.to(device)

for param in model.parameters():
    param.requires_grad = False

for param in model.fc.parameters():
    param.requires_grad = True


# Training loop

os.makedirs("checkpoints", exist_ok=True)


criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-2)
from torch.optim.lr_scheduler import StepLR

scheduler = StepLR(optimizer, step_size=10, gamma=0.1)  # Reduce LR every 10 epochs

epochs = 30  
wandb.init(project="tiny-imagenet-finetune", name="resnet50-run", config={
    "epochs": 10,
    "batch_size": train_loader.batch_size,
    "lr": optimizer.param_groups[0]['lr'],
    "architecture": "resnet50",
    "dataset": "Tiny ImageNet"
})


# Training loop
for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch}"):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # Accumulate metrics
        running_loss += loss.item() * inputs.size(0)  # sum of losses
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / total
    train_acc = 100. * correct / total

    if (epoch+1) % 10 == 0:
        save_path = f"checkpoints/resnet50_epoch{epoch+1}.pth"
        torch.save(model.state_dict(), save_path)
        print(f"Saved model at {save_path}")

    # Validation
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for val_inputs, val_labels in val_loader:
            val_inputs, val_labels = val_inputs.to(device), val_labels.to(device)
            val_outputs = model(val_inputs)
            _, val_pred = val_outputs.max(1)
            val_total += val_labels.size(0)
            val_correct += val_pred.eq(val_labels).sum().item()

    val_acc = 100. * val_correct / val_total
    scheduler.step()

    # Logging
    wandb.log({
        "epoch": epoch,
        "train_loss": avg_loss,
        "train_accuracy": train_acc,
        "val_accuracy": val_acc
    })

    print(f"[Epoch {epoch}] Loss: {avg_loss:.4f}, Accuracy: {train_acc:.2f}%")
    print(f"Validation Accuracy: {val_acc:.2f}%")


wandb.finish()