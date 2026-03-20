# -*- coding: utf-8 -*-
"""
数据可视化脚本 - 显示训练数据样本
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def visualize_training_data(data_dir='./selfpick/train', samples_per_class=4):
    """
    可视化训练数据中的样本
    
    Args:
        data_dir: 数据目录路径
        samples_per_class: 每个类别显示的样本数
    """
    
    if not os.path.exists(data_dir):
        print(f"❌ 数据目录不存在: {data_dir}")
        return
    
    # 获取所有类别
    classes = sorted([d for d in os.listdir(data_dir) 
                     if os.path.isdir(os.path.join(data_dir, d))])
    
    if not classes:
        print("❌ 未找到任何数据")
        return
    
    class_names = ['nahida', 'xinhai', 'zhongli', 'leidianjiangjun', 'wendi']
    
    # 创建图表
    fig, axes = plt.subplots(len(classes), samples_per_class, 
                            figsize=(12, 10))
    fig.suptitle('训练数据样本展示', fontsize=16, fontweight='bold')
    
    for idx, class_id in enumerate(classes):
        class_path = os.path.join(data_dir, class_id)
        images = [f for f in os.listdir(class_path) 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # 获取该类别的样本
        sample_images = images[:samples_per_class]
        
        for sample_idx, img_file in enumerate(sample_images):
            img_path = os.path.join(class_path, img_file)
            try:
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                ax = axes[idx, sample_idx]
                ax.imshow(img)
                ax.axis('off')
                
                if sample_idx == 0:
                    class_name = class_names[int(class_id)] if int(class_id) < len(class_names) else class_id
                    ax.set_ylabel(f'{class_name}\n({len(images)} 张)', 
                                fontsize=10, fontweight='bold')
            except Exception as e:
                print(f"读取 {img_path} 失败: {e}")
                continue
    
    plt.tight_layout()
    plt.savefig('data_samples.png', dpi=150, bbox_inches='tight')
    print("✓ 数据样本已保存到 data_samples.png")
    plt.show()

def show_data_statistics(train_dir='./selfpick/train', 
                         val_dir='./selfpick/validation'):
    """显示数据统计信息"""
    
    print("\n" + "="*60)
    print("📊 数据统计信息")
    print("="*60)
    
    class_names = ['nahida', 'xinhai', 'zhongli', 'leidianjiangjun', 'wendi']
    
    def get_stats(directory, split_name):
        print(f"\n{split_name}集数据:")
        print("-" * 40)
        
        total = 0
        if os.path.exists(directory):
            for class_id in sorted(os.listdir(directory)):
                class_path = os.path.join(directory, class_id)
                if os.path.isdir(class_path):
                    count = len([f for f in os.listdir(class_path)
                               if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                    class_name = class_names[int(class_id)] if int(class_id) < len(class_names) else class_id
                    
                    # 计算类别内图像尺寸信息
                    images = [f for f in os.listdir(class_path)
                             if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    
                    sizes = []
                    for img_file in images[:5]:  # 只检查前5张
                        try:
                            img_path = os.path.join(class_path, img_file)
                            img = cv2.imread(img_path)
                            if img is not None:
                                h, w = img.shape[:2]
                                sizes.append((h, w))
                        except:
                            pass
                    
                    if sizes:
                        avg_h = np.mean([s[0] for s in sizes])
                        avg_w = np.mean([s[1] for s in sizes])
                        size_info = f" [{int(avg_h)}x{int(avg_w)}]"
                    else:
                        size_info = ""
                    
                    print(f"  {class_name:15} (类别{class_id}): {count:3} 张{size_info}")
                    total += count
        
        print(f"  {'总计':15}: {total:3} 张")
        return total
    
    train_total = get_stats(train_dir, "训练")
    val_total = get_stats(val_dir, "验证")
    
    print("\n" + "-" * 40)
    print(f"{'总计':15}: {train_total + val_total:3} 张")
    print(f"{'训练/验证比例':15}: {train_total}:{val_total}")
    
    if train_total > 0:
        ratio = val_total / train_total
        print(f"{'验证集占比':15}: {ratio*100:.1f}%")
    
    print("="*60 + "\n")

if __name__ == '__main__':
    print("🔍 数据可视化工具\n")
    
    # 显示统计信息
    show_data_statistics()
    
    # 显示样本
    print("正在加载训练数据样本...\n")
    try:
        visualize_training_data(samples_per_class=4)
    except Exception as e:
        print(f"❌ 显示样本失败: {e}")
        print("   请确保已运行 pipeline.py 处理数据")
