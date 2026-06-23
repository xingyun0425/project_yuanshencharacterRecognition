# -*- coding: utf-8 -*-
"""
完整的数据处理和训练流程脚本
步骤：1. 爬虫下载图像  2. 人脸检测提取  3. 数据分割  4. 模型训练
"""

import os
import shutil
import cv2
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

def init_folders():
    """初始化文件夹结构"""
    folders = ['./data', './selfpick/train', './selfpick/validation']
    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)
    print("✓ 文件夹结构初始化完成")

def extract_faces_to_train(class_name, class_index):
    """
    从原始数据提取人脸，保存到训练集
    Args:
        class_name: 类别名称 (e.g., 'nahida')
        class_index: 类别索引 (e.g., '0')
    """
    model_bin = "./models/models/face_detector/opencv_face_detector_uint8.pb"
    config_text = "./models/models/face_detector/opencv_face_detector.pbtxt"
    
    try:
        net_face = cv2.dnn.readNetFromTensorflow(model_bin, config=config_text)
    except:
        print(f"❌ 无法加载人脸检测模型，请检查路径")
        return False
    
    data_folder = f'./data/{class_index}'
    output_folder = f'./selfpick/train/{class_index}'
    
    if not os.path.exists(data_folder):
        print(f"❌ 数据文件夹不存在: {data_folder}")
        return False
    
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # 获取该类别所有图像
    image_files = sorted([f for f in os.listdir(data_folder) if f.endswith('.png')])
    print(f"\n处理类别 {class_name} ({len(image_files)} 张图像)...")
    
    count = 0
    for img_file in image_files:
        try:
            frame = cv2.imread(os.path.join(data_folder, img_file))
            if frame is None:
                continue
            
            h, w, c = frame.shape
            blobImage = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), 
                                             (104.0, 177.0, 123.0), False, False)
            net_face.setInput(blobImage)
            cvOut = net_face.forward()
            
            for detection in cvOut[0, 0, :, :]:
                score = float(detection[2])
                if score > 0.5:
                    left = int(detection[3] * w)
                    top = int(detection[4] * h)
                    right = int(detection[5] * w)
                    bottom = int(detection[6] * h)
                    
                    # 确保坐标有效
                    left = max(0, left)
                    top = max(0, top)
                    right = min(w, right)
                    bottom = min(h, bottom)
                    
                    if left >= right or top >= bottom:
                        continue
                    
                    pic = frame[top:bottom, left:right]
                    if pic.size == 0:
                        continue
                    
                    # 调整大小为 240x320
                    resized = cv2.resize(pic, (240, 320))
                    
                    # 保存
                    save_path = os.path.join(output_folder, f'face_{count}.png')
                    cv2.imwrite(save_path, resized)
                    count += 1
                    
                    if count % 10 == 0:
                        print(f"  已提取 {count} 张人脸...")
        except Exception as e:
            print(f"  处理 {img_file} 出错: {e}")
            continue
    
    print(f"✓ 成功提取 {count} 张人脸到 {output_folder}")
    return count

def split_data(class_index, test_size=0.2):
    """将数据分割为训练集和验证集"""
    train_folder = f'./selfpick/train/{class_index}'
    val_folder = f'./selfpick/validation/{class_index}'
    
    if not os.path.exists(train_folder):
        print(f"❌ 训练文件夹不存在: {train_folder}")
        return
    
    Path(val_folder).mkdir(parents=True, exist_ok=True)
    
    # 获取所有图像
    images = [f for f in os.listdir(train_folder) if f.endswith('.png')]
    
    if len(images) == 0:
        print(f"❌ {train_folder} 中没有图像")
        return
    
    # 分割
    train_imgs, val_imgs = train_test_split(images, test_size=test_size, random_state=42)
    
    # 移动验证集图像
    for img in val_imgs:
        src = os.path.join(train_folder, img)
        dst = os.path.join(val_folder, img)
        shutil.move(src, dst)
    
    print(f"✓ 类别 {class_index}: 训练集 {len(train_imgs)} 张，验证集 {len(val_imgs)} 张")

def show_data_summary():
    """显示数据统计"""
    print("\n" + "="*50)
    print("数据统计：")
    print("="*50)
    
    for split in ['train', 'validation']:
        split_dir = f'./selfpick/{split}'
        total = 0
        if os.path.exists(split_dir):
            for class_dir in os.listdir(split_dir):
                class_path = os.path.join(split_dir, class_dir)
                if os.path.isdir(class_path):
                    count = len([f for f in os.listdir(class_path) if f.endswith('.png')])
                    print(f"  {split}/{class_dir}: {count} 张")
                    total += count
        print(f"  {split} 总计: {total} 张")
    print("="*50 + "\n")

if __name__ == '__main__':
    print("="*50)
    print("字符识别数据处理流程")
    print("="*50)
    
    # 第1步：初始化
    init_folders()
    
    # 第2步：定义类别
    classes = {
        '0': 'nahida',
        '1': 'xinhai', 
        '2': 'zhongli',
        '3': 'leidianjiangjun',
        '4': 'wendi'
    }
    
    print("\n第2步：提取人脸...")
    for class_index, class_name in classes.items():
        extract_faces_to_train(class_name, class_index)
    
    print("\n第3步：分割数据...")
    for class_index in classes.keys():
        split_data(class_index, test_size=0.2)
    
    show_data_summary()
    
    print("✓ 数据处理完成！")
    print("下一步运行: python train_pytorch.py")
