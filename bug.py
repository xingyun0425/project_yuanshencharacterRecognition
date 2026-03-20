# -*- coding: utf-8 -*-

"""
@file bug.py
原神角色识别 - 网络爬虫数据采集
从百度图片下载原神5个角色的图片用于训练
角色: 纳西妲(nahida), 辛焱(xinhai), 钟离(zhongli), 雷电将军(leidianjiangjun), 温迪(wendi)
"""

import re
import requests
from urllib import error
import os
import time
import cv2
import numpy as np

def download_genshin_characters():
    """
    自动下载原神5个角色的图片
    """
    
    # 原神5个角色配置（对应 recognizer.py 中的 class_names）
    characters = {
        0: {
            "name": "nahida",
            "cn_name": "纳西妲",
            "keywords": ["原神纳西妲", "纳西妲", "小草神", "小纳"]
        },
        1: {
            "name": "xinhai", 
            "cn_name": "辛焱",
            "keywords": ["原神辛焱", "辛焱", "女侠", "火元素"]
        },
        2: {
            "name": "zhongli",
            "cn_name": "钟离",
            "keywords": ["原神钟离", "钟离", "岩神", "摩拉克斯"]
        },
        3: {
            "name": "leidianjiangjun",
            "cn_name": "雷电将军",
            "keywords": ["原神雷电将军", "雷电将军", "雷神", "雷电"]
        },
        4: {
            "name": "wendi",
            "cn_name": "温迪",
            "keywords": ["原神温迪", "温迪", "风神", "吟游诗人"]
        }
    }
    
    print("\n" + "="*70)
    print("原神角色识别 - 网络爬虫数据采集")
    print("="*70)
    
    headers = {
        'Accept-Language': 'zh-CN,zh;q=0.8,zh-TW;q=0.7,zh-HK;q=0.5,en-US;q=0.3,en;q=0.2',
        'Connection': 'keep-alive',
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Upgrade-Insecure-Requests': '1'
    }
    
    sess = requests.Session()
    sess.headers = headers
    
    total_downloaded = 0
    
    for class_idx, char_info in characters.items():
        char_name = char_info["name"]
        cn_name = char_info["cn_name"]
        keywords = char_info["keywords"]
        
        # 创建输出文件夹
        output_folder = os.path.join('selfpick', 'train', str(class_idx))
        os.makedirs(output_folder, exist_ok=True)
        
        print(f"\n【类别 {class_idx}】{cn_name} ({char_name})")
        
        for kwd in keywords:
            count = download_from_baidu(kwd, output_folder, sess, num_per_keyword=400)
            total_downloaded += count
            time.sleep(1)
    
    print("\n" + "="*70)
    print(f"✓ 总共下载 {total_downloaded} 张原神角色图片")
    print("="*70)
    print("\n下一步:")
    print("1. 检查 selfpick/train/ 文件夹中的图片质量")
    print("2. 运行: python train.py  (分割数据和训练)")
    print("3. 运行: python recognizer.py  (测试识别效果)")
    print()

def download_from_baidu(keyword, output_folder, sess, num_per_keyword=400):
    """
    从百度图片下载指定关键词的图片
    """
    url_template = 'https://image.baidu.com/search/flip?tn=baiduimage&ie=utf-8&word=' + keyword + '&pn='
    
    print(f"  关键词: {keyword}", end='', flush=True)
    
    downloaded_count = 0
    pn = 0
    consecutive_fails = 0
    
    while downloaded_count < num_per_keyword and pn < 5000 and consecutive_fails < 5:
        try:
            url = url_template + str(pn)
            result = sess.get(url, timeout=10, allow_redirects=False)
            
            # 从HTML中提取图片URL
            pic_urls = re.findall('"objURL":"(.*?)",', result.text, re.S)
            
            if not pic_urls:
                consecutive_fails += 1
                pn += 60
                time.sleep(0.5)
                continue
            
            consecutive_fails = 0
            
            # 下载每个图片
            for pic_url in pic_urls:
                if downloaded_count >= num_per_keyword:
                    break
                
                try:
                    if not pic_url:
                        continue
                    
                    # 下载图片
                    pic_response = requests.get(pic_url, timeout=8)
                    if pic_response.status_code == 200:
                        # 转换为 OpenCV 格式
                        img_array = np.frombuffer(pic_response.content, np.uint8)
                        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                        
                        # 检查图片有效性
                        if img is not None and img.shape[0] > 50 and img.shape[1] > 50:
                            # 调整到 240x320（与 collect_video.py 一致）
                            resized = cv2.resize(img, (240, 320))
                            
                            # 保存图片
                            existing_count = len([f for f in os.listdir(output_folder) 
                                                if f.endswith('.png')])
                            save_path = os.path.join(output_folder, f'image_{existing_count}.png')
                            cv2.imwrite(save_path, resized)
                            
                            downloaded_count += 1
                            print(".", end='', flush=True)
                
                except Exception as e:
                    pass
            
            pn += 60
            time.sleep(0.5)  # 避免被反爬虫限制
        
        except error.HTTPError as e:
            consecutive_fails += 1
            pn += 60
            time.sleep(1)
        except Exception as e:
            consecutive_fails += 1
            time.sleep(2)
    
    print(f" ✓ {downloaded_count}张")
    return downloaded_count

if __name__ == '__main__':
    try:
        download_genshin_characters()
    except KeyboardInterrupt:
        print("\n\n已停止下载")
    except Exception as e:
        print(f"\n错误: {e}")
