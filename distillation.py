import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.amp import GradScaler, autocast
import timm
from timm.models.vision_transformer import VisionTransformer
from tqdm import tqdm
import wandb
import os
import shutil

# Initialize wandb
wandb.init(project="cv-project", name="vit_16-imagenet-distillation", config={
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
val_dataset   = datasets.ImageFolder(root=val_images_dir, transform=transform_val)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

# Load the teacher model
teacher_model = timm.create_model('resnet50', pretrained=False, num_classes=200)
teacher_model.load_state_dict(torch.load('resnet50_epoch30.pth'))
teacher_model = teacher_model.to(device)
teacher_model.eval()


class DistillationLoss(nn.Module):
    def __init__(self, base_criterion, distill_weight=0.5, temperature=1.0):
        super().__init__()
        self.base_criterion = base_criterion
        self.distill_weight = distill_weight
        self.temperature = temperature
        self.kl_div = nn.KLDivLoss(reduction='batchmean')

    def forward(self, student_logits, teacher_logits, targets):
        # Unpack student outputs: classification and distillation outputs.
        student_cls, student_distill = student_logits
        cls_loss = self.base_criterion(student_cls, targets)
        distill_loss = self.kl_div(
            nn.functional.log_softmax(student_distill / self.temperature, dim=1),
            nn.functional.softmax(teacher_logits / self.temperature, dim=1)
        ) * (self.temperature ** 2)
        return (1 - self.distill_weight) * cls_loss + self.distill_weight * distill_loss


class DistillableViT(VisionTransformer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Add a distillation token (1, 1, embed_dim)
        self.dist_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.head_distill = nn.Linear(self.embed_dim, self.num_classes) if self.num_classes > 0 else nn.Identity()
        
        # Resize the positional embeddings to account for the extra distillation token.
        old_pos_embed = self.pos_embed  # shape: [1, 1+num_patches, embed_dim]
        old_num_tokens = old_pos_embed.shape[1]  # typically 197 for vit_base_patch16_224 (1 cls + 196 patches)
        new_num_tokens = old_num_tokens + 1         # now 1 cls + 1 distill + 196 = 198
        new_pos_embed = torch.zeros(1, new_num_tokens, self.embed_dim, device=old_pos_embed.device)
        # Copy the original embeddings (first token is cls, rest are patch embeddings)
        new_pos_embed[:, :old_num_tokens] = old_pos_embed
        # Initialize the new distillation token positional embedding
        nn.init.trunc_normal_(new_pos_embed[:, -1:], std=0.02)
        self.pos_embed = nn.Parameter(new_pos_embed)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        # Expand class token and distillation token for the batch.
        cls_tokens = self.cls_token.expand(B, -1, -1)  # shape: [B, 1, embed_dim]
        dist_tokens = self.dist_token.expand(B, -1, -1)  # shape: [B, 1, embed_dim]
        # Concatenate: [cls_token, dist_token, patch embeddings]
        x = torch.cat((cls_tokens, dist_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        # Output head for classification is applied to the class token.
        cls_out = self.head(x[:, 0])
        # Output head for distillation is applied to the distillation token.
        distill_out = self.head_distill(x[:, 1])
        return cls_out, distill_out

# 4. Create the student model (ViT) with distillation support.
model = DistillableViT(img_size=224, patch_size=16, num_classes=200, depth=12)
model = model.to(device)

# 5. Loss & Optimizer
criterion = DistillationLoss(nn.CrossEntropyLoss(), distill_weight=0.5, temperature=1.0)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
scaler = GradScaler()

# 6. Accuracy helper
def top_k_accuracy(output, target, k=5):
    _, pred = output.topk(k, 1, True, True)
    correct = pred.eq(target.view(-1, 1).expand_as(pred))
    return correct[:, :k].float().sum().item()

# 7. Training and Validation
def train_vit(model, teacher_model, train_loader, val_loader, optimizer, criterion, device, num_epochs):
    for epoch in range(num_epochs):
        model.train()
        teacher_model.eval()
        running_loss = 0.0
        top1_correct = 0
        top5_correct = 0
        total = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            with autocast(device_type="cuda"):
                student_cls, student_distill = model(images)
                with torch.no_grad():
                    teacher_logits = teacher_model(images)
                loss = criterion((student_cls, student_distill), teacher_logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            _, predicted = student_cls.max(1)
            total += labels.size(0)
            top1_correct += predicted.eq(labels).sum().item()
            top5_correct += top_k_accuracy(student_cls, labels, k=5)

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

        # Validate using the teacher model as well
        validate_vit(model, teacher_model, val_loader, criterion, device, epoch + 1)


def validate_vit(model, teacher_model, val_loader, criterion, device, epoch):
    model.eval()
    total = 0
    top1_correct = 0
    top5_correct = 0
    loss_sum = 0.0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            student_cls, student_distill = model(images)
            teacher_logits = teacher_model(images)
            loss = criterion((student_cls, student_distill), teacher_logits, labels)

            loss_sum += loss.item() * images.size(0)
            _, predicted = student_cls.max(1)
            total += labels.size(0)
            top1_correct += predicted.eq(labels).sum().item()
            top5_correct += top_k_accuracy(student_cls, labels, k=5)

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
train_vit(model, teacher_model, train_loader, val_loader, optimizer, criterion, device, num_epochs)
