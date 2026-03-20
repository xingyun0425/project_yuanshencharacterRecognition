# -*- coding: utf-8 -*-
"""
模型评估脚本 - 计算精度、绘制性能曲线
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

device = torch.device('cpu')

# ============ 模型定义 ============
class CharacterCNN(nn.Module):
    def __init__(self):
        super(CharacterCNN, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(256 * 20 * 15, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 5),
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# ============ 数据集 ============
class ImageFolderDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []
        self.class_to_idx = {}
        
        for class_idx, class_name in enumerate(sorted(os.listdir(root_dir))):
            class_path = os.path.join(root_dir, class_name)
            if os.path.isdir(class_path):
                self.class_to_idx[class_name] = class_idx
                for img_name in os.listdir(class_path):
                    if img_name.endswith(('.png', '.jpg', '.jpeg')):
                        self.images.append(os.path.join(class_path, img_name))
                        self.labels.append(class_idx)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        
        return image, label

def evaluate():
    """评估模型"""
    
    # 加载验证数据集
    val_transform = transforms.Compose([
        transforms.Resize((320, 240)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    val_dataset = ImageFolderDataset('./selfpick/validation', transform=val_transform)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    class_names = ['纳西妲', '辛焱', '钟离', '雷电将军', '温迪']
    
    # 加载模型
    print("="*60)
    print("加载模型...")
    model = CharacterCNN().to(device)
    model.load_state_dict(torch.load('character_best.pth', map_location=device))
    model.eval()
    print("模型加载完成！")
    print("="*60 + "\n")
    
    # 评估
    all_preds = []
    all_labels = []
    correct = 0
    total = 0
    
    print("正在评估模型...")
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算指标
    accuracy = 100 * correct / total
    print(f"\n总体精度: {accuracy:.2f}%")
    print(f"正确分类: {correct}/{total}\n")
    
    # 分类报告
    print("详细分类报告:")
    print("="*60)
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print(report)
    
    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    
    # ============ 绘图 ============
    fig = plt.figure(figsize=(14, 5))
    
    # 混淆矩阵热力图（matplotlib）
    ax1 = fig.add_subplot(121)
    im = ax1.imshow(cm, cmap='Blues')
    plt.colorbar(im, ax=ax1)
    # 手动标注
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax1.text(j, i, f"{cm[i, j]}", ha='center', va='center', color='black')
    ax1.set_xticks(range(len(class_names)))
    ax1.set_xticklabels(class_names, rotation=45, ha='right')
    ax1.set_yticks(range(len(class_names)))
    ax1.set_yticklabels(class_names)
    ax1.set_title('混淆矩阵', fontsize=14, fontweight='bold')
    ax1.set_ylabel('真实标签', fontsize=12)
    ax1.set_xlabel('预测标签', fontsize=12)
    
    # 每个类别的精度
    ax2 = fig.add_subplot(122)
    per_class_acc = np.diag(cm) / cm.sum(axis=1)
    colors = plt.cm.viridis(np.linspace(0, 1, len(class_names)))
    bars = ax2.bar(class_names, per_class_acc * 100, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('准确率 (%)', fontsize=12)
    ax2.set_title('各角色识别精度', fontsize=14, fontweight='bold')
    ax2.set_ylim([0, 105])
    ax2.axhline(y=accuracy, color='r', linestyle='--', linewidth=2, label=f'平均: {accuracy:.1f}%')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    # 在柱子上标注数值
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('evaluation_report.png', dpi=150, bbox_inches='tight')
    print("\n✓ 评估报告已保存: evaluation_report.png")
    plt.show()
    
    # ============ 统计信息 ============
    print("\n" + "="*60)
    print("各类别样本分布:")
    print("="*60)
    for i, class_name in enumerate(class_names):
        count = (np.array(all_labels) == i).sum()
        correct_count = ((np.array(all_labels) == i) & (np.array(all_preds) == i)).sum()
        print(f"{class_name:10s}: {correct_count}/{count} 正确 ({100*correct_count/count:.1f}%)")

if __name__ == '__main__':
    evaluate()
