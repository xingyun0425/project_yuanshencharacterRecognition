import cv2
import numpy as np
import time
import torch
import torch.nn as nn
import os
from PIL import Image
from torchvision import transforms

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


def process_image_folder(input_dir='images', output_dir='output_images'):
    """批量检测图片并保存标注结果到输出文件夹。"""
    if not os.path.exists(input_dir):
        print(f"未找到输入文件夹: {input_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    # 加载人脸检测模型
    net_face = cv2.dnn.readNetFromTensorflow(model_bin, config=config_text)

    # 加载PyTorch角色识别模型
    device = torch.device('cpu')
    model = CharacterCNN().to(device)
    model.load_state_dict(torch.load('character_best.pth', map_location=device))
    model.eval()

    # 预处理
    val_transform = transforms.Compose([
        transforms.Resize((320, 240)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    files = [f for f in os.listdir(input_dir) if os.path.splitext(f.lower())[1] in exts]
    if not files:
        print(f"在 {input_dir} 中未找到图片文件")
        return

    conf_thresh = 0.4  # 提高阈值减少误检
    nms_thresh = 0.3   # 降低NMS阈值，更积极去重
    adjust = 0.15
    for name in files:
        in_path = os.path.join(input_dir, name)
        frame = cv2.imread(in_path)
        if frame is None:
            print(f"跳过无法读取的文件: {name}")
            continue

        h, w, _ = frame.shape
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0), False, False)
        net_face.setInput(blob)
        cvOut = net_face.forward()

        detections = []
        for det in cvOut[0, 0, :, :]:
            score = float(det[2])
            if score > conf_thresh:
                detections.append(det)

        # NMS 去除重复检测
        if len(detections) > 0:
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
            
            detections = detections[keep]

        for det in detections:
            score = float(det[2])
            if score <= conf_thresh:
                continue
            sleft = int(det[3] * w)
            stop = int(det[4] * h)
            sright = int(det[5] * w)
            sbottom = int(det[6] * h)
            left = int(det[3] * w * adjust)
            top = int(det[4] * h * adjust)
            right = int((1 - adjust * (1 - det[5])) * w)
            bottom = int((1 - adjust * (1 - det[6])) * h)

            left, top, right, bottom = max(0, left), max(0, top), min(w, right), min(h, bottom)
            if left >= right or top >= bottom:
                continue

            cv2.rectangle(frame, (sleft, stop), (sright, sbottom), (255, 0, 0), 2)
            face_roi = frame[top:bottom, left:right]
            if face_roi.size == 0:
                continue

            f_pil = Image.fromarray(cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB))
            f_tensor = val_transform(f_pil).unsqueeze(0).to(device)
            with torch.no_grad():
                prediction = model(f_tensor)
                confidence = torch.softmax(prediction, dim=1)[0]

            max_conf = confidence.max().item()
            pred_idx = confidence.argmax().item()
            if max_conf >= 0.5:
                result = f"{class_names[pred_idx]} ({max_conf:.2%})"
            else:
                result = 'unknown character'

            y_text = stop if stop > 40 else sbottom + 40
            cv2.putText(frame, result, (sleft, y_text), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 2, cv2.LINE_AA)

        # 兜底：检测不到人脸时，对整图做分类
        if len(detections) == 0:
            print(f"  未检测到人脸，使用整图分类...")
            center_y, center_x = h // 2, w // 2
            crop_h, crop_w = min(h, 800), min(w, 600)
            y1 = max(0, center_y - crop_h // 2)
            y2 = min(h, y1 + crop_h)
            x1 = max(0, center_x - crop_w // 2)
            x2 = min(w, x1 + crop_w)
            
            whole_roi = frame[y1:y2, x1:x2]
            if whole_roi.size > 0:
                f_pil = Image.fromarray(cv2.cvtColor(whole_roi, cv2.COLOR_BGR2RGB))
                f_tensor = val_transform(f_pil).unsqueeze(0).to(device)
                with torch.no_grad():
                    prediction = model(f_tensor)
                    confidence = torch.softmax(prediction, dim=1)[0]
                
                max_conf = confidence.max().item()
                pred_idx = confidence.argmax().item()
                result = f"{class_names[pred_idx]} ({max_conf:.2%})"
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(frame, result, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2, cv2.LINE_AA)
                print(f"  整图分类结果: {result}")

        out_name = os.path.splitext(name)[0] + '_annotated.jpg'
        out_path = os.path.join(output_dir, out_name)
        cv2.imwrite(out_path, frame)
        print(f"已保存: {out_path}，检测到 {len(detections)} 张人脸")

def get_face_data(): 
    # 加载人脸检测模型
    net_face = cv2.dnn.readNetFromTensorflow(model_bin, config = config_text)
    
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
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    camera = cv2.VideoCapture('test.mp4')
    #camera = cv2.VideoCapture(0)
    count = 1
    conf_thresh = 0.4  # 提高阈值减少误检
    nms_thresh = 0.3    # 降低NMS阈值，更积极去重
    adjust = 0.2
    while True:
        ret, frame = camera.read()
        if not ret:
            print("End of video or cannot read frame")
            break
        h, w, c = frame.shape
        blobImage = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0), False, False)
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
            
            detections = detections[keep]
        
        # 在一个循环中处理所有人脸
        for detection in detections:
            score = float(detection[2])
            objIndex = int(detection[1])
            if score > conf_thresh:
                sleft = int(detection[3] * w)
                stop = int(detection[4] * h)
                sright = int(detection[5] * w)
                sbottom = int(detection[6] * h)
                left = int(detection[3] * w * adjust)
                top = int(detection[4] * h * adjust)
                right = int((1 - adjust * (1 - detection[5])) * w)
                bottom = int((1 - adjust * (1 - detection[6])) * h)
            
                # Ensure valid coordinates
                left = max(0, left)
                top = max(0, top)
                right = min(w, right)
                bottom = min(h, bottom)
                
                if left >= right or top >= bottom:
                    continue
                
                img = cv2.rectangle(frame, (sleft, stop), (sright, sbottom), (255, 0, 0), 2)

                f = frame[top:bottom, left:right]
                if f.size == 0:
                    continue
                
                # 转换为PIL图像用于预处理
                f_pil = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                f_tensor = val_transform(f_pil).unsqueeze(0).to(device)
                
                # PyTorch推理
                with torch.no_grad():
                    prediction = model(f_tensor)
                    confidence = torch.softmax(prediction, dim=1)[0]
                
                # 获取预测结果
                max_conf = confidence.max().item()
                pred_idx = confidence.argmax().item()
                print(f"预测: {class_names[pred_idx]} 置信度: {max_conf:.2%}")
                
                if max_conf >= 0.5:
                    result = f"{class_names[pred_idx]} ({max_conf:.2%})"
                else:
                    result = 'unknown character'
                
                if stop > 40:
                    cv2.putText(frame, result, (sleft, stop), font, 2, (255, 0, 0), 2, cv2.LINE_AA)
                else:
                    cv2.putText(frame, result, (sleft, sbottom + 40), font, 2, (255, 0, 0), 2, cv2.LINE_AA)
                count += 1
        
        # 显示FPS（只显示一次）
        if len(detections) > 0:
            fps_label = f"检测到 {len(detections)} 个人脸"
            cv2.putText(frame, fps_label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
        cv2.imshow('pic', frame)
        
        if cv2.waitKey(10) & 0xff == ord(' '):
            break

    camera.release()
    cv2.destroyAllWindows()

if __name__=='__main__':
    if os.path.exists('images'):
        process_image_folder('images', 'output_images')
    else:
        get_face_data()