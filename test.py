#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频下载测试脚本
用于测试video接口并下载视频到本地
"""

import requests
import os
import time
from urllib.parse import urlencode
import json

def download_video_from_api(
    prompt="夜晚下起雨，女孩蹲下来捡起一朵破败的小红花，镜头快速推近",
    negative_prompt="",
    width=480,
    height=768,
    length=81,
    fps=16,
    image_url="https://oss-uat.xuebangsoft.net/347c0128-96d0-4fab-8d80-22641c19e116.png",
    base_url="https://chuansir-framepack.ms.show",
    output_dir="./downloaded_videos"
):
    """
    从API下载视频到本地
    
    Args:
        prompt: 视频生成提示词
        negative_prompt: 负向提示词
        width: 视频宽度
        height: 视频高度
        length: 视频长度（帧数）
        fps: 视频帧率
        image_url: 输入图像URL（可选）
        base_url: API服务器地址
        output_dir: 输出目录
    
    Returns:
        生成的视频文件路径，如果失败返回None
    """
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 构建请求参数
    params = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "length": length,
        "fps": fps
    }
    
    if image_url:
        params["image_url"] = image_url
    
    # 构建完整的URL
    api_url = f"{base_url}/video"
    
    print(f"🚀 开始请求视频生成...")
    print(f"📍 API地址: {api_url}")
    print(f"📝 提示词: {prompt}")
    print(f"📐 分辨率: {width}x{height}")
    print(f"⏱️ 长度: {length}帧, 帧率: {fps}FPS")
    
    try:
        # 发送GET请求
        print("⏳ 正在生成视频，请稍候...")
        start_time = time.time()
        
        response = requests.get(api_url, params=params, timeout=300)  # 5分钟超时
        
        end_time = time.time()
        generation_time = end_time - start_time
        
        print(f"⌛ 生成耗时: {generation_time:.2f}秒")
        
        # 检查响应状态
        if response.status_code == 200:
            # 检查内容类型
            content_type = response.headers.get('content-type', '')
            print(f"📄 响应内容类型: {content_type}")
            
            if 'video/mp4' in content_type:
                # 生成文件名
                timestamp = int(time.time())
                filename = f"video_{timestamp}.mp4"
                filepath = os.path.join(output_dir, filename)
                
                # 保存视频文件
                with open(filepath, 'wb') as f:
                    f.write(response.content)
                
                file_size = len(response.content)
                print(f"✅ 视频下载成功!")
                print(f"📁 保存路径: {filepath}")
                print(f"📊 文件大小: {file_size / 1024 / 1024:.2f} MB")
                
                return filepath
                
            elif 'application/json' in content_type:
                # 可能是错误响应
                try:
                    error_data = response.json()
                    print(f"❌ API返回错误: {error_data}")
                except:
                    print(f"❌ API返回非JSON错误: {response.text}")
                return None
            else:
                print(f"❌ 意外的内容类型: {content_type}")
                print(f"📄 响应内容预览: {response.text[:200]}...")
                return None
                
        else:
            print(f"❌ HTTP错误: {response.status_code}")
            print(f"📄 错误信息: {response.text}")
            return None
            
    except requests.exceptions.Timeout:
        print("⏰ 请求超时，视频生成可能需要更长时间")
        return None
    except requests.exceptions.ConnectionError:
        print("🔌 连接错误，请确保服务器正在运行")
        return None
    except Exception as e:
        print(f"💥 发生错误: {str(e)}")
        return None

def test_video_generation():
    """
    测试视频生成功能
    """
    print("🎬 开始测试视频生成功能...")
    
    # 测试用例
    test_cases = [
        {
            "name": "默认测试",
            "prompt": "夜晚下起雨，女孩蹲下来捡起一朵破败的小红花，镜头快速推近",
            "negative_prompt": "",
            "width": 480,
            "height": 768,
            "length": 25,  # 较短的视频用于测试
            "fps": 16
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'='*50}")
        print(f"🧪 测试用例 {i}: {test_case['name']}")
        print(f"{'='*50}")
        
        result = download_video_from_api(
            prompt=test_case["prompt"],
            negative_prompt=test_case["negative_prompt"],
            width=test_case["width"],
            height=test_case["height"],
            length=test_case["length"],
            fps=test_case["fps"]
        )
        
        if result:
            print(f"✅ 测试用例 {i} 成功")
        else:
            print(f"❌ 测试用例 {i} 失败")
        
        # 测试间隔
        if i < len(test_cases):
            print("⏸️ 等待5秒后进行下一个测试...")
            time.sleep(5)

def check_server_status(base_url="https://chuansir-framepack.ms.show/"):
    """
    检查服务器状态
    """
    print("🔍 检查服务器状态...")
    try:
        response = requests.get(base_url, timeout=10)
        if response.status_code == 200:
            print("✅ 服务器运行正常")
            return True
        else:
            print(f"⚠️ 服务器响应异常: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ 无法连接到服务器: {str(e)}")
        print("请确保运行了 python app.py")
        return False

if __name__ == "__main__":
    print("🎬 Wan视频下载测试工具")
    print("=" * 50)
    
    # 检查服务器状态
    if not check_server_status():
        exit(1)
    
    # 选择操作模式
    print("\n请选择操作模式:")
    print("1. 运行全部测试用例")
    print("2. 自定义视频生成")
    print("3. 退出")
    
    try:
        choice = input("请输入选择 (1-3): ").strip()
        
        if choice == "1":
            test_video_generation()
        elif choice == "2":
            print("\n🎨 自定义视频生成")
            prompt = input("请输入提示词: ").strip() or "a beautiful sunset"
            negative_prompt = input("请输入负向提示词 (可选): ").strip()
            
            try:
                width = int(input("请输入宽度 (默认480): ") or "480")
                height = int(input("请输入高度 (默认768): ") or "768")
                length = int(input("请输入长度/帧数 (默认25): ") or "25")
                fps = int(input("请输入帧率 (默认16): ") or "16")
            except ValueError:
                print("❌ 参数输入错误，使用默认值")
                width, height, length, fps = 480, 768, 25, 16
            
            result = download_video_from_api(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                length=length,
                fps=fps
            )
            
            if result:
                print(f"\n🎉 视频生成完成: {result}")
            else:
                print("\n❌ 视频生成失败")
                
        elif choice == "3":
            print("👋 再见!")
        else:
            print("❌ 无效选择")
            
    except KeyboardInterrupt:
        print("\n\n👋 用户取消操作，再见!")
    except Exception as e:
        print(f"\n💥 程序错误: {str(e)}")
