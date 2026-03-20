# -*- coding: utf-8 -*-
"""
视频角色识别检测器
支持：视频文件检测、摄像头实时检测、保存标注视频
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import os
import argparse

# ============ 配置 ============
model_bin = "./models/models/face_detector/opencv_face_detector_uint8.pb"
config_text = "./models/models/face_detector/opencv_face_detector.pbtxt"
class_names = ['nahita', 'xinhai', 'zhongli', 'raiden_shogun', 'venti']

# ============ PyTorch 模型定义 ============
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


def nms_detections(detections, w, h, nms_thresh=0.3):
    """应用 NMS (Non-Maximum Suppression) 去除重叠检测"""
    if len(detections) == 0:
        return np.array([])
    
    detections = np.array(detections)
    boxes = detections[:, 3:7] * np.array([w, h, w, h])
    scores = detections[:, 2]
    
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    area = (x2 - x1) * (y2 - y1)
    
    keep = []
    idx = np.argsort(scores)[::-1]
    
    while idx.size > 0:
        i = idx[0]
        keep.append(i)
        
        if idx.size == 1:
            break
        
        xx1 = np.maximum(x1[i], x1[idx[1:]])
        yy1 = np.maximum(y1[i], y1[idx[1:]])
        xx2 = np.minimum(x2[i], x2[idx[1:]])
        yy2 = np.minimum(y2[i], y2[idx[1:]])
        
        w_inter = np.maximum(0, xx2 - xx1)
        h_inter = np.maximum(0, yy2 - yy1)
        inter = w_inter * h_inter
        
        union = area[i] + area[idx[1:]] - inter
        iou = inter / union
        
        idx = idx[1:][iou <= nms_thresh]
    
    return detections[keep]


def detect_video(video_path, output_path=None, show_window=True, conf_thresh=0.4, nms_thresh=0.3):
    """
    检测视频中的角色
    
    Args:
        video_path: 视频文件路径，或 0 表示摄像头
        output_path: 输出视频路径，None 表示不保存
        show_window: 是否显示实时窗口
        conf_thresh: 人脸检测置信度阈值
        nms_thresh: NMS IOU 阈值
    """
    
    print("="*60)
    print("正在初始化模型...")
    print("="*60)
    
    # 加载人脸检测模型
    net_face = cv2.dnn.readNetFromTensorflow(model_bin, config=config_text)
    
    # 加载PyTorch角色识别模型
    device = torch.device('cpu')
    model = CharacterCNN().to(device)
    model.load_state_dict(torch.load('character_best.pth', map_location=device))
    model.eval()
    
    # 图像预处理
    val_transform = transforms.Compose([
        transforms.Resize((320, 240)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    print("✓ 模型加载完成\n")
    
    # 打开视频
    if video_path == 0:
        print("正在打开摄像头...")
        camera = cv2.VideoCapture(0)
    else:
        print(f"正在打开视频: {video_path}")
        camera = cv2.VideoCapture(video_path)
    
    if not camera.isOpened():
        print(f"❌ 无法打开视频源: {video_path}")
        return
    
    # 获取视频信息
    fps = int(camera.get(cv2.CAP_PROP_FPS))
    width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(camera.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"视频信息: {width}x{height} @ {fps} FPS")
    if video_path != 0:
        print(f"总帧数: {total_frames}")
    print("="*60 + "\n")
    
    # 初始化视频写入器
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"将保存输出到: {output_path}\n")
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    frame_count = 0
    adjust = 0.2  # 脸部区域扩展系数
    
    print("开始处理视频...")
    print("按 空格键 暂停/继续，按 ESC 键退出\n")
    
    paused = False
    
    while True:
        if not paused:
            ret, frame = camera.read()
            if not ret:
                print("\n视频处理完成或无法读取帧")
                break
            
            frame_count += 1
            h, w, c = frame.shape
            
            # 人脸检测
            blobImage = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), 
                                             (104.0, 177.0, 123.0), False, False)
            net_face.setInput(blobImage)
            cvOut = net_face.forward()
            
            # 收集所有检测结果
            detections = []
            for detection in cvOut[0, 0, :, :]:
                score = float(detection[2])
                if score > conf_thresh:
                    detections.append(detection)
            
            # NMS 去除重复检测
            if len(detections) > 0:
                detections = nms_detections(detections, w, h, nms_thresh)
            
            # 处理每个检测到的人脸
            for detection in detections:
                score = float(detection[2])
                if score > conf_thresh:
                    # 计算脸部区域
                    sleft = int(detection[3] * w)
                    stop = int(detection[4] * h)
                    sright = int(detection[5] * w)
                    sbottom = int(detection[6] * h)
                    
                    # 扩展区域用于分类
                    left = int(detection[3] * w * adjust)
                    top = int(detection[4] * h * adjust)
                    right = int((1 - adjust * (1 - detection[5])) * w)
                    bottom = int((1 - adjust * (1 - detection[6])) * h)
                    
                    # 确保坐标有效
                    left = max(0, left)
                    top = max(0, top)
                    right = min(w, right)
                    bottom = min(h, bottom)
                    
                    if left >= right or top >= bottom:
                        continue
                    
                    # 绘制检测框
                    cv2.rectangle(frame, (sleft, stop), (sright, sbottom), (255, 0, 0), 2)
                    
                    # 提取脸部区域
                    face_roi = frame[top:bottom, left:right]
                    if face_roi.size == 0:
                        continue
                    
                    # 转换为PIL图像用于预处理
                    f_pil = Image.fromarray(cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB))
                    f_tensor = val_transform(f_pil).unsqueeze(0).to(device)
                    
                    # PyTorch推理
                    with torch.no_grad():
                        prediction = model(f_tensor)
                        confidence = torch.softmax(prediction, dim=1)[0]
                    
                    # 获取预测结果
                    max_conf = confidence.max().item()
                    pred_idx = confidence.argmax().item()
                    
                    if max_conf >= 0.5:
                        result = f"{class_names[pred_idx]} ({max_conf:.2%})"
                    else:
                        result = 'unknown'
                    
                    # 标注结果
                    y_text = stop - 10 if stop > 40 else sbottom + 30
                    cv2.putText(frame, result, (sleft, y_text), font, 1.0, 
                              (255, 0, 0), 2, cv2.LINE_AA)
            
            # 显示检测统计
            if len(detections) > 0:
                info_text = f"Frame {frame_count} | Detected: {len(detections)} faces"
            else:
                info_text = f"Frame {frame_count} | No face detected"
            
            cv2.putText(frame, info_text, (10, 30), font, 0.8, (0, 255, 0), 2)
            
            # 保存当前帧
            current_frame = frame.copy()
        
        # 显示窗口
        if show_window:
            cv2.imshow('Character Detection', current_frame)
        
        # 写入输出视频
        if writer and not paused:
            writer.write(current_frame)
        
        # 键盘控制
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            print("\n用户中断")
            break
        elif key == ord(' '):  # 空格键暂停/继续
            paused = not paused
            print("暂停" if paused else "继续")
        
        # 显示进度
        if video_path != 0 and frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0
            print(f"进度: {frame_count}/{total_frames} ({progress:.1f}%)")
    
    # 清理资源
    camera.release()
    if writer:
        writer.release()
        print(f"\n✓ 输出视频已保存: {output_path}")
    if show_window:
        cv2.destroyAllWindows()
    
    print(f"\n总共处理了 {frame_count} 帧")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='原神角色视频检测器')
    parser.add_argument('--input', '-i', default='test2.mp4', 
                       help='输入视频路径 (使用 0 表示摄像头)')
    parser.add_argument('--output', '-o', default=None,
                       help='输出视频路径 (不指定则不保存)')
    parser.add_argument('--no-show', action='store_true',
                       help='不显示实时窗口')
    parser.add_argument('--conf', type=float, default=0.4,
                       help='人脸检测置信度阈值 (默认: 0.4)')
    parser.add_argument('--nms', type=float, default=0.3,
                       help='NMS IOU 阈值 (默认: 0.3)')
    
    args = parser.parse_args()
    
    # 转换输入
    video_input = 0 if args.input == '0' else args.input
    
    # 检查输入文件
    if video_input != 0 and not os.path.exists(video_input):
        print(f"❌ 找不到视频文件: {video_input}")
        return
    
    # 运行检测
    detect_video(
        video_path=video_input,
        output_path=args.output,
        show_window=not args.no_show,
        conf_thresh=args.conf,
        nms_thresh=args.nms
    )


if __name__ == '__main__':
    # 如果没有命令行参数，使用默认设置
    import sys
    if len(sys.argv) == 1:
        print("使用默认设置检测 test2.mp4")
        print("使用方法: python video_detector.py --help 查看更多选项\n")
        detect_video('test2.mp4', show_window=True)
    else:
        main()
