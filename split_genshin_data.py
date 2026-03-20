"""
数据分割脚本 - 将采集的原神角色数据分为训练集和验证集（8:2比例）
"""

import os
import shutil
import random

def split_genshin_dataset():
    """分割原神角色数据集"""
    
    train_src = 'selfpick/train'
    val_dst = 'selfpick/validation'
    
    characters = {
        0: "纳西妲(nahida)",
        1: "辛焱(xinhai)",
        2: "钟离(zhongli)",
        3: "雷电将军(leidianjiangjun)",
        4: "温迪(wendi)"
    }
    
    print("\n" + "="*70)
    print("原神角色数据分割 - 训练集(80%) vs 验证集(20%)")
    print("="*70)
    
    # 创建验证集目录
    for i in range(5):
        val_dir = os.path.join(val_dst, str(i))
        os.makedirs(val_dir, exist_ok=True)
    
    total_train = 0
    total_val = 0
    
    # 对每个角色分割
    for class_idx in range(5):
        train_class_dir = os.path.join(train_src, str(class_idx))
        val_class_dir = os.path.join(val_dst, str(class_idx))
        
        if not os.path.exists(train_class_dir):
            print(f"⚠ 类别 {class_idx} {characters[class_idx]} 不存在")
            continue
        
        # 获取所有图片
        images = [f for f in os.listdir(train_class_dir) 
                 if f.endswith(('.png', '.jpg', '.jpeg'))]
        
        if not images:
            print(f"⚠ 类别 {class_idx} {characters[class_idx]} 无图片")
            continue
        
        # 清空验证集该类
        for f in os.listdir(val_class_dir):
            try:
                os.remove(os.path.join(val_class_dir, f))
            except:
                pass
        
        # 随机选择 20% 作为验证集
        val_count = max(1, len(images) // 5)
        val_images = random.sample(images, val_count)
        
        # 移动到验证集
        for img in val_images:
            src = os.path.join(train_class_dir, img)
            dst = os.path.join(val_class_dir, img)
            shutil.move(src, dst)
        
        train_count = len(images) - val_count
        total_train += train_count
        total_val += val_count
        
        print(f"类别 {class_idx} {characters[class_idx]:15}: 训练 {train_count:3} 张 | 验证 {val_count:3} 张")
    
    print("\n" + "-"*70)
    print(f"总计: 训练 {total_train} 张 | 验证 {total_val} 张 | 合计 {total_train + total_val} 张")
    print("="*70 + "\n")

if __name__ == '__main__':
    split_genshin_dataset()
