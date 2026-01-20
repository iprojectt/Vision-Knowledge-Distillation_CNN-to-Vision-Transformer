import torch
import torchvision
import torchvision.models as models
import torch.nn as nn
import numpy as np
import cv2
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
import os
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

data_dir = os.path.expanduser("/scratch/iron_man/tiny_imagenet")

val_dir = os.path.join(data_dir, "tiny-imagenet-200", "val")
print("Validation class folders:", os.listdir(val_dir))


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x + torch.randn_like(x) * 0.01),  # add slight noise
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_dataset = ImageFolder(val_dir, transform=transform)

val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

print(f"Val size: {len(val_dataset)}")



model = models.resnet50()
model.fc = nn.Linear(model.fc.in_features,200)
model.load_state_dict(torch.load("checkpoints/resnet50_epoch30.pth"))
model.cuda()


def compute_topk_accuracy(model, dataloader, k_list=[1, 3, 5]):
    model.eval()
    correct = {k: 0 for k in k_list}
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.cuda()
            labels = labels.cuda()
            outputs = model(images)

            # Get top-k predictions
            _, preds = outputs.topk(max(k_list), dim=1, largest=True, sorted=True)

            for k in k_list:
                correct_k = preds[:, :k].eq(labels.view(-1, 1)).sum().item()
                correct[k] += correct_k

            total += labels.size(0)

    acc = {f"Top-{k}": 100.0 * correct[k] / total for k in k_list}
    return acc




accuracy = compute_topk_accuracy(model, val_loader, k_list=[1, 3, 5])
print("Validation Accuracy:")
for k, v in accuracy.items():
    print(f"{k}: {v:.2f}%")


"""------------------------------------------------------per-class-statistics------------------------------------------------------"""


from collections import defaultdict
import torch.nn.functional as F

def compute_per_class_accuracy(model, dataloader, num_classes=200, k_list=[1]):
    model.eval()
    
    class_correct = {k: defaultdict(int) for k in k_list}
    class_total = defaultdict(int)

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)

            _, pred_topk = outputs.topk(max(k_list), dim=1, largest=True, sorted=True)

            for i in range(labels.size(0)):
                label = labels[i].item()
                class_total[label] += 1
                for k in k_list:
                    if label in pred_topk[i, :k].tolist():
                        class_correct[k][label] += 1

    # Compute accuracy for each class
    per_class_acc = {f"Top-{k}": {} for k in k_list}
    for k in k_list:
        for cls in range(num_classes):
            correct = class_correct[k][cls]
            total = class_total[cls]
            acc = 100.0 * correct / total if total > 0 else 0.0
            per_class_acc[f"Top-{k}"][cls] = acc

    return per_class_acc





def get_per_class_accuracy_and_predictions(model, dataloader, num_classes=200):
    model.eval()
    correct_per_class = defaultdict(int)
    total_per_class = defaultdict(int)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images, labels = images.cuda(), labels.cuda()
            outputs = model(images)
            _, preds = outputs.topk(1, dim=1)

            for label, pred in zip(labels, preds.squeeze()):
                total_per_class[label.item()] += 1
                if label.item() == pred.item():
                    correct_per_class[label.item()] += 1

            all_preds.extend(preds.squeeze().cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Compute accuracy
    per_class_acc = {
        cls_idx: 100.0 * correct_per_class[cls_idx] / total_per_class[cls_idx]
        for cls_idx in range(num_classes)
        if total_per_class[cls_idx] > 0
    }

    return per_class_acc, all_labels, all_preds


per_class_acc = compute_per_class_accuracy(model, val_loader, num_classes=200, k_list=[1, 3, 5])

with open(os.path.join(data_dir, "tiny-imagenet-200", "words.txt")) as f:
    wnid_to_words = dict(line.strip().split('\t') for line in f.readlines())

with open(os.path.join(data_dir, "tiny-imagenet-200", "wnids.txt")) as f:
    wnids = [line.strip() for line in f.readlines()]

class_id_to_word = {i: wnid_to_words[wnid] for i, wnid in enumerate(wnids)}

# Print with class names
print("\nPer-class Top-1 Accuracy:")
for cls_id, acc in per_class_acc["Top-1"].items():
    print(f"{class_id_to_word[cls_id]}: {acc:.2f}%")


import pandas as pd
def save_per_class_accuracy_to_csv(per_class_acc, class_id_to_word, output_path="per_class_accuracy.csv"):
    rows = []
    for cls_id in per_class_acc["Top-1"]:
        name = class_id_to_word.get(cls_id, f"class_{cls_id}")
        row = {
            "Class ID": cls_id,
            "Class Name": name,
            "Top-1 Accuracy": per_class_acc["Top-1"][cls_id],
            "Top-3 Accuracy": per_class_acc["Top-3"][cls_id],
            "Top-5 Accuracy": per_class_acc["Top-5"][cls_id],
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Per-class accuracy saved to: {output_path}")

import matplotlib.pyplot as plt

def plot_per_class_accuracy(per_class_acc, save_path="per_class_top1_accuracy.png"):
    class_indices = list(per_class_acc.keys())
    scores = [per_class_acc[idx] for idx in class_indices]

    plt.figure(figsize=(20, 6))
    plt.bar(class_indices, scores)
    plt.xlabel("Class Index")
    plt.ylabel("Top-1 Accuracy (%)")
    plt.title("Per-Class Top-1 Accuracy")
    plt.xticks(class_indices, class_indices, rotation=90)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()




from sklearn.metrics import confusion_matrix
import seaborn as sns
import numpy as np

def compute_confusion_matrix(model, dataloader, num_classes=200):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Confusion Matrix Pass"):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))

def plot_confusion_matrix(y_true, y_pred, save_path="cnf_matrix.png"):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(200))  # assuming 200 classes
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, cmap="Blues", xticklabels=False, yticklabels=False)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Class Index")
    plt.ylabel("True Class Index")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# Save to CSV
#save_per_class_accuracy_to_csv(per_class_acc, class_id_to_word)

# Bar Plot
# plot_per_class_accuracy(per_class_acc,save_path="per_class_top1_accuracy.png")

# Confusion Matrix
# cm = compute_confusion_matrix(model, val_loader)
# plot_confusion_matrix(cm, class_id_to_word, max_classes=20)




per_class_acc, all_labels, all_preds = get_per_class_accuracy_and_predictions(model, val_loader)

# Save plots
plot_per_class_accuracy(per_class_acc, save_path="per_class_top1_accuracy.png")
plot_confusion_matrix(all_labels, all_preds, save_path="confusion_matrix.png")


