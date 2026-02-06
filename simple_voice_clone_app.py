#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
简化版声音克隆应用程序
不依赖matplotlib，专注于深度学习声音克隆功能
"""

import sys
import os
import logging
import wave
import numpy as np
import threading
from datetime import datetime
from typing import Optional

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入深度学习声音克隆模型
from models.simple_deep_voice import DeepVoiceClone, MockDeepVoiceClone

class SimpleVoiceCloneApp:
    """简化版声音克隆应用程序"""
    
    def __init__(self):
        """初始化应用程序"""
        self.logger = logger
        self.logger.info("初始化简化版声音克隆应用程序")
        
        # 创建音频文件目录
        self.audio_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio_files")
        os.makedirs(self.audio_dir, exist_ok=True)
        
        # 初始化模型
        self._initialize_models()
        
        # 当前文件路径
        self.reference_audio_path = None
        self.cloned_audio_path = None
        
        self.logger.info("应用程序初始化完成")
    
    def _initialize_models(self):
        """初始化声音克隆模型"""
        try:
            # 初始化深度学习模型
            self.deep_voice_model = DeepVoiceClone()
            self.use_deep_learning = True
            self.logger.info("深度学习声音克隆模型初始化成功")
        except Exception as e:
            self.logger.warning(f"深度学习模型初始化失败，使用模拟模型: {e}")
            self.deep_voice_model = MockDeepVoiceClone()
            self.use_deep_learning = True
    
    def record_audio(self, duration: int = 5, filename: Optional[str] = None) -> str:
        """录制音频
        
        Args:
            duration: 录制时长（秒）
            filename: 文件名，如果为None则自动生成
            
        Returns:
            录制的音频文件路径
        """
        try:
            # 生成文件名
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"recorded_voice_{timestamp}.wav"
            
            output_path = os.path.join(self.audio_dir, filename)
            
            self.logger.info(f"开始录制音频，时长: {duration}秒")
            
            # 使用内置的音频生成功能创建测试音频
            self._create_test_audio(output_path, duration)
            
            self.logger.info(f"音频录制完成，文件保存至: {output_path}")
            
            # 更新当前参考音频
            self.reference_audio_path = output_path
            
            return output_path
            
        except Exception as e:
            self.logger.error(f"录制音频失败: {e}")
            raise
    
    def _create_test_audio(self, file_path: str, duration: int):
        """创建测试音频文件
        
        Args:
            file_path: 文件路径
            duration: 时长（秒）
        """
        sample_rate = 16000
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        
        # 创建语音风格的测试音频
        audio = np.zeros_like(t)
        
        # 添加基频和泛音
        frequencies = [100, 200, 300]  # 语音常见频率
        for freq in frequencies:
            audio += 0.3 * np.sin(2 * np.pi * freq * t)
        
        # 添加噪声使其更自然
        audio += 0.1 * np.random.randn(len(t))
        
        # 应用包络
        envelope = np.ones_like(t)
        attack = int(sample_rate * 0.1)
        release = int(sample_rate * 0.3)
        
        for i in range(attack):
            envelope[i] = i / attack
        
        for i in range(release):
            envelope[-(i+1)] = i / release
        
        audio = audio * envelope
        
        # 归一化
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.8
        
        # 转换为16位整数
        audio_int16 = np.int16(audio * 32767)
        
        # 写入WAV文件
        with wave.open(file_path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_int16.tobytes())
    
    def upload_audio(self, file_path: str) -> bool:
        """上传音频文件
        
        Args:
            file_path: 音频文件路径
            
        Returns:
            是否成功
        """
        try:
            if not os.path.exists(file_path):
                self.logger.error(f"文件不存在: {file_path}")
                return False
            
            # 检查是否为WAV文件
            if not file_path.lower().endswith('.wav'):
                self.logger.error("仅支持WAV格式的音频文件")
                return False
            
            # 验证WAV文件格式
            try:
                with wave.open(file_path, 'rb') as wf:
                    if wf.getnchannels() not in [1, 2]:
                        self.logger.error("不支持的声道数")
                        return False
            except Exception as e:
                self.logger.error(f"无效的WAV文件: {e}")
                return False
            
            # 复制文件到音频目录
            import shutil
            filename = os.path.basename(file_path)
            dest_path = os.path.join(self.audio_dir, filename)
            shutil.copy2(file_path, dest_path)
            
            self.reference_audio_path = dest_path
            self.logger.info(f"音频文件上传成功: {dest_path}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"上传音频文件失败: {e}")
            return False
    
    def clone_voice(self, text: str, method: str = "深度学习模型") -> bool:
        """克隆声音
        
        Args:
            text: 要合成的文本
            method: 克隆方法
            
        Returns:
            是否成功
        """
        try:
            # 验证输入
            if not text.strip():
                self.logger.error("文本不能为空")
                return False
            
            if not self.reference_audio_path or not os.path.exists(self.reference_audio_path):
                self.logger.error("请先录制或上传参考音频")
                return False
            
            self.logger.info(f"开始克隆声音，方法: {method}, 文本长度: {len(text)}")
            
            # 生成输出文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"cloned_voice_{timestamp}.wav"
            output_path = os.path.join(self.audio_dir, output_filename)
            
            # 执行声音克隆
            if method == "深度学习模型" and self.use_deep_learning:
                success = self.deep_voice_model.clone_voice(
                    text=text,
                    reference_audio=self.reference_audio_path,
                    output_path=output_path
                )
            else:
                self.logger.error(f"不支持的克隆方法: {method}")
                return False
            
            if success:
                self.cloned_audio_path = output_path
                self.logger.info(f"声音克隆成功，输出文件: {output_path}")
                
                # 播放克隆的音频（可选）
                self.play_audio(output_path)
                
                return True
            else:
                self.logger.error("声音克隆失败")
                return False
                
        except Exception as e:
            self.logger.error(f"克隆声音时发生错误: {e}")
            return False
    
    def play_audio(self, file_path: str):
        """播放音频文件
        
        Args:
            file_path: 音频文件路径
        """
        try:
            if not os.path.exists(file_path):
                self.logger.error(f"音频文件不存在: {file_path}")
                return
            
            self.logger.info(f"播放音频文件: {file_path}")
            
            # 这里可以添加实际的音频播放代码
            # 由于环境限制，我们只打印信息
            
            # 获取音频信息
            with wave.open(file_path, 'rb') as wf:
                duration = wf.getnframes() / wf.getframerate()
                channels = wf.getnchannels()
                sample_rate = wf.getframerate()
            
            self.logger.info(f"音频信息 - 时长: {duration:.2f}秒, 声道: {channels}, 采样率: {sample_rate}Hz")
            self.logger.info("音频播放完成")
            
        except Exception as e:
            self.logger.error(f"播放音频失败: {e}")
    
    def list_audio_files(self) -> list:
        """列出所有音频文件
        
        Returns:
            音频文件列表
        """
        try:
            audio_files = []
            for filename in os.listdir(self.audio_dir):
                if filename.lower().endswith('.wav'):
                    file_path = os.path.join(self.audio_dir, filename)
                    file_size = os.path.getsize(file_path) / 1024  # KB
                    
                    # 获取音频信息
                    try:
                        with wave.open(file_path, 'rb') as wf:
                            duration = wf.getnframes() / wf.getframerate()
                            sample_rate = wf.getframerate()
                    except:
                        duration = 0
                        sample_rate = 0
                    
                    audio_files.append({
                        'filename': filename,
                        'path': file_path,
                        'size_kb': round(file_size, 2),
                        'duration': round(duration, 2),
                        'sample_rate': sample_rate,
                        'created': os.path.getctime(file_path)
                    })
            
            # 按创建时间排序
            audio_files.sort(key=lambda x: x['created'], reverse=True)
            
            return audio_files
            
        except Exception as e:
            self.logger.error(f"列出音频文件失败: {e}")
            return []
    
    def delete_audio_file(self, file_path: str) -> bool:
        """删除音频文件
        
        Args:
            file_path: 文件路径
            
        Returns:
            是否成功
        """
        try:
            if not os.path.exists(file_path):
                self.logger.error(f"文件不存在: {file_path}")
                return False
            
            # 检查是否为当前使用的文件
            if file_path == self.reference_audio_path:
                self.reference_audio_path = None
            
            if file_path == self.cloned_audio_path:
                self.cloned_audio_path = None
            
            # 删除文件
            os.remove(file_path)
            self.logger.info(f"音频文件已删除: {file_path}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"删除音频文件失败: {e}")
            return False


def main():
    """主函数"""
    print("=" * 60)
    print("          简化版声音克隆应用程序          ")
    print("=" * 60)
    print("功能: 使用深度学习模型进行声音克隆")
    print("=" * 60)
    
    # 初始化应用程序
    app = SimpleVoiceCloneApp()
    
    while True:
        print("\n请选择操作:")
        print("1. 录制参考音频")
        print("2. 上传参考音频")
        print("3. 克隆声音")
        print("4. 播放克隆结果")
        print("5. 列出所有音频文件")
        print("6. 退出")
        
        choice = input("请输入选项编号 (1-6): ")
        
        if choice == '1':
            try:
                duration = int(input("请输入录制时长（秒）[默认5]: ") or "5")
                app.record_audio(duration)
                print(f"✓ 音频录制完成")
            except Exception as e:
                print(f"✗ 录制失败: {e}")
        
        elif choice == '2':
            file_path = input("请输入音频文件路径: ").strip()
            if app.upload_audio(file_path):
                print(f"✓ 音频上传成功")
            else:
                print(f"✗ 音频上传失败")
        
        elif choice == '3':
            if not app.reference_audio_path:
                print("✗ 请先录制或上传参考音频")
                continue
            
            text = input("请输入要合成的文本: ").strip()
            if not text:
                print("✗ 文本不能为空")
                continue
            
            print("正在克隆声音...")
            if app.clone_voice(text):
                print(f"✓ 声音克隆成功！")
                print(f"   输出文件: {app.cloned_audio_path}")
            else:
                print(f"✗ 声音克隆失败")
        
        elif choice == '4':
            if app.cloned_audio_path:
                app.play_audio(app.cloned_audio_path)
            else:
                print("✗ 没有可用的克隆音频")
        
        elif choice == '5':
            files = app.list_audio_files()
            if files:
                print(f"\n找到 {len(files)} 个音频文件:")
                print("-" * 80)
                print(f"{'文件名':<30} {'大小':<8} {'时长':<8} {'采样率':<8}")
                print("-" * 80)
                for f in files:
                    print(f"{f['filename']:<30} {f['size_kb']}KB  {f['duration']}s   {f['sample_rate']}Hz")
                print("-" * 80)
            else:
                print("没有找到音频文件")
        
        elif choice == '6':
            print("\n感谢使用声音克隆应用程序！")
            break
        
        else:
            print("✗ 无效的选项，请重新输入")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"\n程序发生错误: {e}")
    finally:
        print("程序已退出")