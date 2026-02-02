
import sys
import subprocess
import os
import tempfile
import time
import asyncio

import torch
import gradio as gr
import numpy as np
import fastapi
import uvicorn
from typing import Optional
from fastapi import Query, Request
from pydantic import BaseModel
from modelscope import snapshot_download
from pathlib import Path
import base64
from io import BytesIO
from PIL import Image
from curl_cffi import requests

# Set HuggingFace mirror for faster downloads in China
os.environ['HUGGINGFACE_HUB_CACHE'] = 'https://hf-mirror.com'
os.environ['TRANSFORMERS_CACHE'] = 'https://hf-mirror.com'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HUGGINGFACE_HUB_URL'] = 'https://hf-mirror.com'

# 打印cuda版本
try:
    print(f"cuda版本: {torch.version.cuda}")
    # 打印nvidia-smi
    print(f"nvidia-smi: {subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout}")
    #打印 pip list
    print(f"triton版本: {subprocess.run(['pip', 'list'], capture_output=True, text=True).stdout}")
    #打印 pip list | grep sageattention
except Exception as e:
    print(f"错误: {e}")
def download_reward_lora_models():
    """下载reward LoRA模型文件"""
    
    # 设置目标路径
    current_dir = Path(__file__).parent
    loras_dir = current_dir / "ComfyUI" / "models" / "loras"
    
    # 确保目标目录存在
    loras_dir.mkdir(parents=True, exist_ok=True)
    
    # 定义reward LoRA文件
    reward_lora_files = [
        "Wan2.2-Fun-A14B-InP-high-noise-MPS.safetensors",
        "Wan2.2-Fun-A14B-InP-low-noise-HPS2.1.safetensors"
    ]
    
    # 检查文件是否已存在
    all_files_exist = True
    for filename in reward_lora_files:
        file_path = loras_dir / filename
        if not file_path.exists():
            all_files_exist = False
            break
    
    if all_files_exist:
        print("reward LoRA模型文件已存在，跳过下载。")
        return True
    
    print("开始下载reward LoRA模型文件...")
    
    try:
        # 使用ModelScope下载模型
        model_dir = snapshot_download(
            model_id="PAI/Wan2.2-Fun-Reward-LoRAs",
            cache_dir=current_dir / "temp_reward_download",
            allow_file_pattern=[
                "Wan2.2-Fun-A14B-InP-high-noise-MPS.safetensors",
                "Wan2.2-Fun-A14B-InP-low-noise-HPS2.1.safetensors"
            ]
        )
        
        print(f"reward模型下载完成，保存在: {model_dir}")
        
        # 移动文件到loras目录
        import shutil
        for filename in reward_lora_files:
            source_file = None
            # 递归查找文件
            print(f"\n正在查找文件: {filename}")
            for root, dirs, files in os.walk(model_dir):
                print(f"  检查目录: {root}")
                if filename in files:
                    source_file = os.path.join(root, filename)
                    print(f"  找到文件: {source_file}")
                    break
            
            if source_file:
                target_file = loras_dir / filename
                print(f"移动 {filename} 到 {target_file}")
                try:
                    # 使用move进行移动操作，节省磁盘空间
                    shutil.move(source_file, target_file)
                    print(f"成功移动文件: {filename}")
                except Exception as move_error:
                    print(f"移动文件失败: {filename}, 错误: {move_error}")
                    # 如果移动失败，尝试复制然后删除源文件
                    try:
                        shutil.copy2(source_file, target_file)
                        os.remove(source_file)
                        print(f"回退到复制+删除模式完成: {filename}")
                    except Exception as fallback_error:
                        print(f"回退操作也失败: {filename}, 错误: {fallback_error}")
            else:
                print(f"警告：未找到文件 {filename}")
        
        # 清理临时下载目录
        try:
            if os.path.exists(current_dir / "temp_reward_download"):
                shutil.rmtree(current_dir / "temp_reward_download")
                print("临时下载目录已清理")
        except Exception as cleanup_error:
            print(f"清理临时目录时出错: {cleanup_error}")
            
    except Exception as e:
        print(f"下载reward LoRA过程中出现错误: {e}")
        return False
    
    print("reward LoRA模型下载完成！")
    return True

def download_nsfw_lora_models():
    """下载NSFW LoRA模型文件"""
    
    # 设置目标路径
    current_dir = Path(__file__).parent
    loras_dir = current_dir / "ComfyUI" / "models" / "loras"
    
    # 确保目标目录存在
    loras_dir.mkdir(parents=True, exist_ok=True)
    
    # 定义NSFW LoRA文件
    nsfw_lora_files = [
        "NSFW-22-H-e8.safetensors",
        "NSFW-22-L-e8.safetensors"
    ]
    
    # 检查文件是否已存在
    all_files_exist = True
    for filename in nsfw_lora_files:
        file_path = loras_dir / filename
        if not file_path.exists():
            all_files_exist = False
            break
    
    if all_files_exist:
        print("NSFW LoRA模型文件已存在，跳过下载。")
        return True
    
    print("开始下载NSFW LoRA模型文件...")
    
    try:
        # 使用ModelScope下载模型
        model_dir = snapshot_download(
            model_id="spawner/wan22-nsfw",
            cache_dir=current_dir / "temp_nsfw_download",
            allow_file_pattern=[
                "NSFW-22-H-e8.safetensors",
                "NSFW-22-L-e8.safetensors"
            ]
        )
        
        print(f"NSFW模型下载完成，保存在: {model_dir}")
        
        # 移动文件到loras目录
        import shutil
        for filename in nsfw_lora_files:
            source_file = None
            # 递归查找文件
            print(f"\n正在查找文件: {filename}")
            for root, dirs, files in os.walk(model_dir):
                print(f"  检查目录: {root}")
                if filename in files:
                    source_file = os.path.join(root, filename)
                    print(f"  找到文件: {source_file}")
                    break
            
            if source_file:
                target_file = loras_dir / filename
                print(f"移动 {filename} 到 {target_file}")
                try:
                    # 使用move进行移动操作，节省磁盘空间
                    shutil.move(source_file, target_file)
                    print(f"成功移动文件: {filename}")
                except Exception as move_error:
                    print(f"移动文件失败: {filename}, 错误: {move_error}")
                    # 如果移动失败，尝试复制然后删除源文件
                    try:
                        shutil.copy2(source_file, target_file)
                        os.remove(source_file)
                        print(f"回退到复制+删除模式完成: {filename}")
                    except Exception as fallback_error:
                        print(f"回退操作也失败: {filename}, 错误: {fallback_error}")
            else:
                print(f"警告：未找到文件 {filename}")
        
        # 清理临时下载目录
        try:
            if os.path.exists(current_dir / "temp_nsfw_download"):
                shutil.rmtree(current_dir / "temp_nsfw_download")
                print("临时下载目录已清理")
        except Exception as cleanup_error:
            print(f"清理临时目录时出错: {cleanup_error}")
            
    except Exception as e:
        print(f"下载NSFW LoRA过程中出现错误: {e}")
        return False
    
    print("NSFW LoRA模型下载完成！")
    return True

def download_wan_models():
    """下载Wan2.2视频模型文件"""
    
    # 设置目标路径
    current_dir = Path(__file__).parent
    diffusion_models_dir = current_dir / "ComfyUI" / "models" / "diffusion_models"
    text_encoders_dir = current_dir / "ComfyUI" / "models" / "text_encoders"
    loras_dir = current_dir / "ComfyUI" / "models" / "loras"
    vae_dir = current_dir / "ComfyUI" / "models" / "vae"
    
    # 确保目标目录存在
    diffusion_models_dir.mkdir(parents=True, exist_ok=True)
    text_encoders_dir.mkdir(parents=True, exist_ok=True)
    loras_dir.mkdir(parents=True, exist_ok=True)
    vae_dir.mkdir(parents=True, exist_ok=True)
    
    # 定义文件映射
    model_files = {
        "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors": diffusion_models_dir,
        "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors": diffusion_models_dir,
        "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors": loras_dir,
        "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors": loras_dir,
        "umt5_xxl_fp8_e4m3fn_scaled.safetensors": text_encoders_dir,
        "wan_2.1_vae.safetensors": vae_dir
    }
    
    # 检查各个目录是否有模型文件
    def check_directory_has_models(directory, expected_extensions=['.safetensors', '.ckpt', '.pt']):
        """检查目录是否包含模型文件"""
        if not directory.exists():
            return False
        for file in directory.iterdir():
            if file.is_file() and file.suffix in expected_extensions:
                return True
        return False
    
    # 检查各个模型目录
    print(f"扩散模型目录: {diffusion_models_dir}")
    diffusion_has_models = check_directory_has_models(diffusion_models_dir)
    text_encoder_has_models = check_directory_has_models(text_encoders_dir)
    loras_has_models = check_directory_has_models(loras_dir)
    vae_has_models = check_directory_has_models(vae_dir)
    
    print(f"扩散模型目录有模型: {diffusion_has_models}")
    print(f"文本编码器目录有模型: {text_encoder_has_models}")
    print(f"LoRA目录有模型: {loras_has_models}")
    print(f"VAE目录有模型: {vae_has_models}")
    
    if diffusion_has_models and text_encoder_has_models and loras_has_models and vae_has_models:
        print("所有模型目录都有模型文件，跳过下载。")
        return True
    
    print("开始下载Wan2.2视频模型文件...")
    
    try:
        # 使用ModelScope下载模型
        model_dir = snapshot_download(
            model_id="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            cache_dir=current_dir / "temp_download",
            allow_file_pattern=[
                "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
                "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
                "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "split_files/vae/wan_2.1_vae.safetensors"
            ]
        )
        
        print(f"模型下载完成，保存在: {model_dir}")
        
        # 显示下载目录结构（调试用）
        print("\n下载目录结构:")
        for root, dirs, files in os.walk(model_dir):
            level = root.replace(model_dir, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f"{indent}{os.path.basename(root)}/")
            subindent = ' ' * 2 * (level + 1)
            for file in files:
                print(f"{subindent}{file}")
        
        # 剪切文件到对应目录（节省磁盘空间）
        import shutil
        for filename, target_dir in model_files.items():
            source_file = None
            # 递归查找文件
            print(f"\n正在查找文件: {filename}")
            for root, dirs, files in os.walk(model_dir):
                print(f"  检查目录: {root}")
                if filename in files:
                    source_file = os.path.join(root, filename)
                    print(f"  找到文件: {source_file}")
                    break
            
            if source_file:
                target_file = target_dir / filename
                print(f"剪切 {filename} 到 {target_file}")
                try:
                    # 使用move进行剪切操作，节省磁盘空间
                    shutil.move(source_file, target_file)
                    print(f"成功剪切文件: {filename}")
                except Exception as move_error:
                    print(f"剪切文件失败: {filename}, 错误: {move_error}")
                    # 如果剪切失败，尝试复制然后删除源文件
                    try:
                        shutil.copy2(source_file, target_file)
                        os.remove(source_file)
                        print(f"回退到复制+删除模式完成: {filename}")
                    except Exception as fallback_error:
                        print(f"回退操作也失败: {filename}, 错误: {fallback_error}")
            else:
                print(f"警告：未找到文件 {filename}")
        
        # 清理空的临时下载目录（剪切后可能还有空目录结构）
        try:
            if os.path.exists(current_dir / "temp_download"):
                shutil.rmtree(current_dir / "temp_download")
                print("临时下载目录已清理")
        except Exception as cleanup_error:
            print(f"清理临时目录时出错: {cleanup_error}")
            
    except Exception as e:
        print(f"下载过程中出现错误: {e}")
        return False
    
    print("Wan2.2视频模型下载完成！")
    return True

# 下载模型（如果需要）
download_wan_models()

# 下载NSFW LoRA模型（如果需要）
download_nsfw_lora_models()
download_reward_lora_models()

# 启动时清理旧的临时文件
def cleanup_old_temp_files():
    """清理启动时的旧临时文件"""
    try:
        import glob
        temp_pattern = os.path.join(tempfile.gettempdir(), "wan_video_*.mp4")
        temp_files = glob.glob(temp_pattern)
        for temp_file in temp_files:
            try:
                # 删除所有旧的临时文件
                os.remove(temp_file)
                print(f"已删除旧的临时文件: {temp_file}")
            except Exception as e:
                print(f"删除临时文件失败: {e}")
        if temp_files:
            print(f"共清理了 {len(temp_files)} 个旧的临时文件")
    except Exception as e:
        print(f"清理临时文件时出错: {e}")

cleanup_old_temp_files()


current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(current_dir)
sys.path.append(parent_dir)
# 导入生成函数
from ComfyUI.python import getVideo



def clear_fn(value):
    return "", "", "None", 480, 768, 81, 16, None, None


def display_pipeline(prompt: str,
                      negative_prompt: str = '',
                      width: int = 480,
                      height: int = 768,
                      length: int = 81,
                      fps: int = 16,
                      image=None):
    # 清理可能存在的临时文件
    try:
        import glob
        temp_pattern = os.path.join(tempfile.gettempdir(), "wan_video_*.mp4")
        temp_files = glob.glob(temp_pattern)
        for temp_file in temp_files:
            try:
                # 只删除超过1小时的临时文件，避免删除正在使用的文件
                if os.path.getmtime(temp_file) < time.time() - 300:
                    os.remove(temp_file)
                    print(f"已删除过期临时文件: {temp_file}")
            except Exception as e:
                print(f"删除临时文件失败: {e}")
    except Exception as e:
        print(f"清理临时文件时出错: {e}")
    if not prompt:
        raise gr.Error('提示词不能为空。')
    
    # 转换图像格式：从numpy数组转换为PIL Image
    if image is not None:
        # 当type="image"时，Gradio返回的是numpy数组
        if isinstance(image, np.ndarray):
            # 确保图像是RGB格式
            if len(image.shape) == 3 and image.shape[2] == 4:  # RGBA
                # 如果是RGBA，转换为RGB
                image = image[:, :, :3]
            elif len(image.shape) == 3 and image.shape[2] == 1:  # 灰度图
                # 如果是灰度图，转换为RGB
                image = np.repeat(image, 3, axis=2)
            
            # 确保像素值在0-255范围内
            if image.dtype == np.float32 or image.dtype == np.float64:
                image = (image * 255).astype(np.uint8)
            
            # 转换为PIL Image
            image = Image.fromarray(image)
            print(f"图像已转换为PIL格式，尺寸: {image.size}")
    
    print(f"生成视频: {prompt}")
    print(f"负向提示词: {negative_prompt}")
    print(f"分辨率: {width}x{height}, 长度: {length}, 帧率: {fps}")
    if width*height > 720*1280:
        raise gr.Error("图片尺寸过大！请确保宽高乘积不超过 720×1280 像素。")
    # 打印nvidia-smi
    print(f"nvidia-smi: {subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout}")
    max_retries = 2  # 最多重试2次
    for attempt in range(max_retries + 1):
        try:
            video_bytes = getVideo(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                length=length,
                fps=fps,
                image=image
            )
            
            # 将字节数据保存为临时文件，供Gradio Video组件使用
            temp_file = tempfile.NamedTemporaryFile(
                delete=False, 
                suffix='.mp4', 
                prefix=f'wan_video_{int(time.time())}_'
            )
            temp_file.write(video_bytes)
            temp_file.close()
            
            print(f"视频已保存到临时文件: {temp_file.name}")
            return temp_file.name
            
        except torch.cuda.OutOfMemoryError as e:
            print(f"第 {attempt + 1} 次尝试时发生CUDA内存不足错误: {str(e)}")
            if attempt < max_retries:
                print("正在清理GPU内存并重新尝试...")
                # 清理GPU内存
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    # 等待一段时间让GPU释放内存
                    time.sleep(2)
            else:
                print("已达到最大重试次数，无法继续执行")
                raise gr.Error(f'GPU内存不足，无法生成视频: {str(e)}')
        except Exception as e:
            print(f"生成视频时出错: {str(e)}")
            raise gr.Error(f'生成视频失败: {str(e)}')

# 创建FastAPI应用
app = fastapi.FastAPI(title="Wan Video Generator", description="基于Wan2.2模型的图生视频服务")

# 创建全局锁，用于video接口的并发控制
video_lock = asyncio.Lock()

# 定义POST请求的JSON入参模型
class VideoGenerationRequest(BaseModel):
    prompt: str = "a cute anime girl picking up an assault rifle and moving quickly"
    negative_prompt: str = ""
    width: int = 480
    height: int = 768
    length: int = 81
    fps: int = 16
    image_url: str = ""

# 添加FastAPI POST接口/video
@app.post("/video")
async def generate_video_api(
    request: Request,
    req_data: VideoGenerationRequest
):
    # 使用锁确保同一时间只有一个请求能够进入
    async with video_lock:
        try:
            print(f"开始处理视频生成请求: {req_data.prompt}")
            print(req_data.image_url)
            # 处理输入图像
            input_image = None
            if req_data.image_url:
                # 获取请求头并传递给图像下载请求
                headers = dict(request.headers)
                print(headers)
                cookie=""
                if "Cookie" in headers:
                    cookie=headers["Cookie"]
                elif "cookie" in headers:
                    cookie=headers["cookie"]
                headers = {
                    "Cookie": cookie,
                    "x-studio-token": headers["x-studio-token"] if "x-studio-token" in headers else "",
                    "authorization": headers["authorization"] if "authorization" in headers else ""
                }
                response = requests.get(req_data.image_url, headers=headers, timeout=10, impersonate="chrome101")
                text = response.text
                input_image = Image.open(BytesIO(response.content))
            
            # 限制参数范围
            width = min(req_data.width, 1280)
            height = min(req_data.height, 1280)
            length = min(req_data.length, 81)
            
            print(f"API生成视频: {req_data.prompt}")
            print(f"负向提示词: {req_data.negative_prompt}")
            print(f"分辨率: {width}x{height}, 长度: {length}, 帧率: {req_data.fps}")
            
            # 直接调用getVideo函数获取视频字节数据，添加内存不足错误处理
            max_retries = 2  # 最多重试2次
            for attempt in range(max_retries + 1):
                try:
                    video_bytes = getVideo(
                        prompt=req_data.prompt,
                        negative_prompt=req_data.negative_prompt,
                        width=width,
                        height=height,
                        length=length,
                        fps=req_data.fps,
                        image=input_image
                    )
                    break  # 成功执行则跳出循环
                except torch.cuda.OutOfMemoryError as e:
                    print(f"第 {attempt + 1} 次尝试时发生CUDA内存不足错误: {str(e)}")
                    if attempt < max_retries:
                        print("正在清理GPU内存并重新尝试...")
                        # 清理GPU内存
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            # 等待一段时间让GPU释放内存
                            time.sleep(2)
                    else:
                        print("已达到最大重试次数，无法继续执行")
                        return fastapi.Response(
                            content=f'{{"status": "error", "message": "GPU内存不足，无法生成视频: {str(e)}"}}',
                            media_type="application/json",
                            status_code=500
                        )
                except Exception as e:
                    print(f"API生成视频时出错: {str(e)}")
                    return fastapi.Response(
                        content=f'{{"status": "error", "message": "{str(e)}"}}',
                        media_type="application/json",
                        status_code=500
                    )
            
            # 设置正确的响应头
            headers = {
                "Content-Type": "video/mp4",
                "Content-Disposition": f"attachment; filename=video_{int(time.time())}.mp4"
            }
            
            print(f"视频生成完成: {req_data.prompt}")
            # 直接返回视频字节数据
            return fastapi.Response(
                content=video_bytes,
                media_type="video/mp4",
                headers=headers
            )
        except Exception as e:
            print(f"API生成视频时出错: {str(e)}")
            return fastapi.Response(
                content=f'{{"status": "error", "message": "{str(e)}"}}',
                media_type="application/json",
                status_code=500
            )



# 创建Gradio界面
with gr.Blocks(title="Wan2.2 图生视频生成器") as demo:
    gr.Markdown("# 🎬 Wan2.2 图生视频生成器")
    gr.Markdown("基于Wan2.2模型的高质量图生视频工具")
    
    with gr.Row():
        with gr.Column(scale=2):
            with gr.Group():
                gr.Markdown("### 📝 提示词设置")
                prompt = gr.Textbox(
                    label='提示词',
                    lines=3,
                    placeholder="输入您想要生成的视频描述...",
                    value="a cute anime girl picking up an assault rifle and moving quickly"
                )
                negative_prompt = gr.Textbox(
                    label='负向提示词', 
                    value='色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走',
                    lines=3,
                    placeholder="输入您不想要的元素..."
                )
            
            with gr.Group():
                gr.Markdown("### 🖼️ 输入图像")
                input_image = gr.Image(
                    label="输入图像（可选）",
                    type="numpy",
                    height=300
                )
            
            with gr.Group():
                gr.Markdown("### ⚙️ 视频参数")
                
                with gr.Row():
                    width = gr.Slider(256, 1280, 480, step=64, label='宽度')
                    height = gr.Slider(256, 1280, 768, step=64, label='高度')
                
                with gr.Row():
                    length = gr.Slider(1, 81, 81, step=1, label='视频长度（帧数）')
                    fps = gr.Slider(8, 30, 16, step=1, label='帧率 (FPS)')
            
            with gr.Row():
                clear = gr.Button("🧹 清除", variant="secondary")
                submit = gr.Button("🚀 生成视频", variant="primary")
        
        with gr.Column(scale=3):
            with gr.Group():
                gr.Markdown("### 🎬 生成结果")
                output_video = gr.Video(label="生成的视频", height=600)
    
    # 添加使用说明
    with gr.Accordion("📋 使用说明", open=False):
        gr.Markdown("""
        ### 参数说明：
        - **提示词**: 描述您想要生成的视频内容和动作
        - **负向提示词**: 描述您不想要的元素
        - **风格**: 选择不同的风格模板
        - **输入图像**: 可选，上传一张图像作为视频的起始帧
        - **宽度/高度**: 视频分辨率，最大1280像素
        - **视频长度**: 视频帧数，最大81帧
        - **帧率**: 视频播放帧率，建议16FPS
        
        ### 使用建议：
        - 较短的视频（<25帧）可以使用较高的帧率
        - 较长的视频建议使用较低的帧率以保证质量
        - 上传输入图像可以获得更好的一致性
        """)

    # 绑定事件
    submit.click(
        fn=display_pipeline, 
        inputs=[prompt, negative_prompt, width, height, length, fps, input_image], 
        outputs=output_video
    )
    

    
    clear.click(
        fn=clear_fn, 
        inputs=clear, 
        outputs=[prompt, negative_prompt, width, height, length, fps, input_image, output_video]
    )

# 将Gradio应用挂载到FastAPI
app = gr.mount_gradio_app(app, demo, path="")

# 使用uvicorn启动服务
if __name__ == "__main__":
    print("🚀 启动Wan2.2图生视频服务...")
    print("📱 Gradio界面: http://localhost:7860")
    
    uvicorn.run(app, host="0.0.0.0", port=7860)
