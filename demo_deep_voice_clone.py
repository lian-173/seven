#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
深度学习声音克隆演示程序
展示完整的声音克隆流程：录制/上传音频 → 提取特征 → 克隆声音 → 播放结果
"""

import os
import sys
import time
import logging
import numpy as np
import wave
from datetime import datetime

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入深度学习声音克隆模型
from models.simple_deep_voice import DeepVoiceClone, MockDeepVoiceClone

class DeepVoiceCloneDemo:
    """深度学习声音克隆演示程序"""
    
    def __init__(self):
        """初始化演示程序"""
        self.logger = logger
        self.logger.info("启动深度学习声音克隆演示程序")
        
        # 创建音频目录
        self.audio_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio_files")
        os.makedirs(self.audio_dir, exist_ok=True)
        
        # 初始化模型
        self._initialize_models()
        
        # 演示状态
        self.reference_audio = None
        self.cloned_audio = None
        
        self.logger.info("演示程序初始化完成")
    
    def _initialize_models(self):
        """初始化声音克隆模型"""
        try:
            # 尝试初始化真实的深度学习模型
            self.model = DeepVoiceClone()
            self.model_type = "深度学习模型"
            self.logger.info("成功加载深度学习声音克隆模型")
        except Exception as e:
            self.logger.warning(f"加载深度学习模型失败，使用模拟模型: {e}")
            self.model = MockDeepVoiceClone()
            self.model_type = "模拟深度学习模型"
    
    def create_demo_audio(self, filename: str, duration: int = 5) -> str:
        """创建演示音频
        
        Args:
            filename: 文件名
            duration: 时长（秒）
            
        Returns:
            文件路径
        """
        file_path = os.path.join(self.audio_dir, filename)
        
        # 生成语音风格的音频
        sample_rate = 16000
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        
        # 创建更自然的"人声"效果
        audio = np.zeros_like(t)
        
        # 模拟人声的基频范围
        base_freq = 150  # 男性声音基频
        audio += 0.6 * np.sin(2 * np.pi * base_freq * t)
        
        # 添加泛音结构
        for i in range(2, 5):
            audio += 0.3 / i * np.sin(2 * np.pi * base_freq * i * t)
        
        # 添加一些"语音"特征
        for i in range(0, len(t), sample_rate // 5):
            if i + sample_rate // 10 < len(t):
                # 添加一些辅音效果
                consonant = np.random.randn(sample_rate // 10) * 0.1
                audio[i:i + sample_rate // 10] += consonant
        
        # 应用语音节奏模式
        for i in range(0, len(t), sample_rate // 2):
            if i + sample_rate // 4 < len(t):
                # 模拟音节的强弱变化
                strength = np.linspace(0.5, 1.0, sample_rate // 4)
                audio[i:i + sample_rate // 4] *= strength
        
        # 添加呼吸声效果
        breath = np.random.randn(int(sample_rate * 0.2)) * 0.05
        audio[:len(breath)] += breath
        
        # 应用动态包络
        envelope = np.ones_like(t)
        attack = int(sample_rate * 0.1)
        release = int(sample_rate * 0.5)
        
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
        
        return file_path
    
    def run_demo(self):
        """运行完整的演示流程"""
        print("\n" + "=" * 60)
        print("        深度学习声音克隆技术演示        ")
        print("=" * 60)
        print(f"使用模型: {self.model_type}")
        print("=" * 60)
        
        try:
            # 步骤1: 创建演示音频
            print("\n[步骤1] 创建演示参考音频...")
            self.reference_audio = self.create_demo_audio("demo_reference.wav", duration=5)
            print(f"✓ 参考音频已创建: {os.path.basename(self.reference_audio)}")
            print(f"  时长: 5秒, 采样率: 16000Hz")
            
            # 步骤2: 提取说话人特征
            print("\n[步骤2] 提取说话人特征...")
            print("正在分析参考音频的声纹特征...")
            
            # 模拟处理时间
            for i in range(3):
                print(f"  处理中 {'.' * (i+1)}", end='\r')
                time.sleep(0.5)
            print()
            
            # 提取嵌入向量
            embedding = self.model.extract_speaker_embedding(self.reference_audio)
            print(f"✓ 成功提取说话人声纹特征")
            print(f"  特征维度: {len(embedding)}维向量")
            print(f"  特征向量: [{', '.join([f'{x:.3f}' for x in embedding[:5]])}, ...]")
            
            # 步骤3: 文本输入
            print("\n[步骤3] 输入要合成的文本")
            demo_texts = [
                "这是一个深度学习声音克隆技术的演示。",
                "人工智能正在改变我们的生活方式。",
                "声音克隆技术可以用于语音合成、配音和无障碍通信。"
            ]
            
            for i, text in enumerate(demo_texts, 1):
                print(f"{i}. {text}")
            
            choice = input("\n请选择文本 (1-3) 或输入自定义文本: ").strip()
            
            if choice.isdigit() and 1 <= int(choice) <= len(demo_texts):
                input_text = demo_texts[int(choice) - 1]
            else:
                input_text = choice if choice else demo_texts[0]
            
            print(f"\n✓ 选定文本: {input_text}")
            
            # 步骤4: 执行声音克隆
            print(f"\n[步骤4] 执行声音克隆 (使用{self.model_type})")
            print("正在生成克隆语音...")
            
            # 生成输出文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"demo_cloned_{timestamp}.wav"
            self.cloned_audio = os.path.join(self.audio_dir, output_filename)
            
            # 显示进度
            steps = 5
            for i in range(steps):
                progress = (i + 1) / steps * 100
                stages = ["文本分析", "特征融合", "频谱生成", "波形合成", "音频优化"]
                print(f"  {stages[i]}: {int(progress)}%", end='\r')
                time.sleep(0.8)
            print()
            
            # 执行克隆
            success = self.model.clone_voice(input_text, self.reference_audio, self.cloned_audio)
            
            if success:
                print(f"\n✓ 声音克隆成功完成！")
                
                # 获取音频信息
                with wave.open(self.cloned_audio, 'rb') as wf:
                    duration = wf.getnframes() / wf.getframerate()
                    sample_rate = wf.getframerate()
                    file_size = os.path.getsize(self.cloned_audio) / 1024
                
                print(f"\n📊 生成结果信息:")
                print(f"  输出文件: {os.path.basename(self.cloned_audio)}")
                print(f"  文件大小: {file_size:.2f} KB")
                print(f"  音频时长: {duration:.2f} 秒")
                print(f"  采样率: {sample_rate} Hz")
                print(f"  文本长度: {len(input_text)} 字符")
                print(f"  字符率: {len(input_text) / duration:.1f} 字符/秒")
                
                # 步骤5: 结果展示
                print("\n[步骤5] 克隆结果")
                print(f"\n🎉 演示完成！")
                print(f"\n生成的音频文件保存在:")
                print(f"  {self.cloned_audio}")
                
                # 显示文件列表
                print(f"\n📁 演示过程中生成的文件:")
                print(f"  1. 参考音频: {os.path.basename(self.reference_audio)}")
                print(f"  2. 克隆结果: {os.path.basename(self.cloned_audio)}")
                
            else:
                print("✗ 声音克隆失败")
                return False
            
            # 步骤6: 技术说明
            print("\n[技术说明]")
            print("\n🔬 深度学习声音克隆技术原理:")
            print("  1. 声纹提取: 从参考音频中提取独特的声纹特征")
            print("  2. 文本处理: 将输入文本转换为语言特征")
            print("  3. 特征融合: 将声纹特征与语言特征结合")
            print("  4. 语音生成: 生成具有目标声纹的语音波形")
            print("  5. 质量优化: 应用音频处理技术提升自然度")
            
            print("\n💡 应用场景:")
            print("  • 个性化语音助手")
            print("  • 多媒体内容配音")
            print("  • 有声读物制作")
            print("  • 无障碍通信工具")
            print("  • 影视后期制作")
            
            return True
            
        except Exception as e:
            self.logger.error(f"演示过程中发生错误: {e}")
            print(f"\n✗ 演示过程中发生错误: {e}")
            return False
    
    def compare_results(self):
        """比较不同方法的克隆结果"""
        if not self.reference_audio:
            print("请先运行演示获取参考音频")
            return
        
        print("\n" + "=" * 60)
        print("          声音克隆结果比较          ")
        print("=" * 60)
        
        try:
            # 使用不同文本进行多次克隆
            compare_texts = [
                "这是第一条测试文本。",
                "这是第二条测试文本，用于比较不同克隆结果。"
            ]
            
            results = []
            
            for i, text in enumerate(compare_texts):
                print(f"\n处理文本 {i+1}: {text}")
                
                output_filename = f"compare_{i+1}_{datetime.now().strftime('%H%M%S')}.wav"
                output_path = os.path.join(self.audio_dir, output_filename)
                
                success = self.model.clone_voice(text, self.reference_audio, output_path)
                
                if success:
                    with wave.open(output_path, 'rb') as wf:
                        duration = wf.getnframes() / wf.getframerate()
                    
                    results.append({
                        'text': text,
                        'file': output_path,
                        'duration': duration,
                        'size_kb': os.path.getsize(output_path) / 1024
                    })
                    
                    print(f"  ✓ 生成成功: {os.path.basename(output_path)} ({duration:.2f}秒)")
            
            if results:
                print(f"\n✓ 成功生成 {len(results)} 个比较样本")
                print("\n📊 比较结果:")
                print(f"{'序号':<4} {'文本':<30} {'时长':<8} {'大小':<8}")
                print("-" * 60)
                
                for i, result in enumerate(results, 1):
                    text_preview = result['text'][:28] + "..." if len(result['text']) > 30 else result['text']
                    print(f"{i:<4} {text_preview:<30} {result['duration']:<8.2f}s {result['size_kb']:<8.2f}KB")
            
        except Exception as e:
            print(f"比较过程中发生错误: {e}")
    
    def list_generated_files(self):
        """列出所有生成的文件"""
        print("\n" + "=" * 60)
        print("          生成文件列表          ")
        print("=" * 60)
        
        try:
            audio_files = []
            for filename in os.listdir(self.audio_dir):
                if filename.endswith('.wav') and (filename.startswith('demo_') or filename.startswith('compare_')):
                    file_path = os.path.join(self.audio_dir, filename)
                    file_size = os.path.getsize(file_path) / 1024
                    created_time = datetime.fromtimestamp(os.path.getctime(file_path))
                    
                    try:
                        with wave.open(file_path, 'rb') as wf:
                            duration = wf.getnframes() / wf.getframerate()
                            sample_rate = wf.getframerate()
                    except:
                        duration = 0
                        sample_rate = 0
                    
                    audio_files.append({
                        'filename': filename,
                        'size_kb': file_size,
                        'duration': duration,
                        'sample_rate': sample_rate,
                        'created': created_time,
                        'path': file_path
                    })
            
            if audio_files:
                audio_files.sort(key=lambda x: x['created'], reverse=True)
                
                print(f"\n找到 {len(audio_files)} 个演示生成的音频文件:")
                print("-" * 80)
                print(f"{'文件名':<35} {'时长':<8} {'大小':<8} {'创建时间':<19}")
                print("-" * 80)
                
                for f in audio_files:
                    created_str = f['created'].strftime('%Y-%m-%d %H:%M:%S')
                    print(f"{f['filename']:<35} {f['duration']:<8.2f}s {f['size_kb']:<8.2f}KB {created_str:<19}")
                
                print("-" * 80)
            else:
                print("没有找到演示生成的音频文件")
                
        except Exception as e:
            print(f"列出文件时发生错误: {e}")


def interactive_mode():
    """交互式模式"""
    demo = DeepVoiceCloneDemo()
    
    while True:
        print("\n请选择操作:")
        print("1. 运行完整演示")
        print("2. 比较不同文本的克隆结果")
        print("3. 查看生成的文件")
        print("4. 退出")
        
        choice = input("\n请输入选项 (1-4): ").strip()
        
        if choice == '1':
            demo.run_demo()
        elif choice == '2':
            demo.compare_results()
        elif choice == '3':
            demo.list_generated_files()
        elif choice == '4':
            print("\n感谢使用深度学习声音克隆演示程序！")
            break
        else:
            print("无效的选项，请重新输入")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("      深度学习声音克隆技术演示程序      ")
    print("=" * 60)
    print("功能:")
    print("  • 展示完整的声音克隆流程")
    print("  • 支持文本到语音的转换")
    print("  • 使用深度学习模型进行声音特征提取")
    print("  • 提供交互式演示界面")
    print("=" * 60)
    
    try:
        # 检查Python版本
        if sys.version_info < (3, 6):
            print("错误: 需要Python 3.6或更高版本")
            return 1
        
        # 检查必要的库
        import numpy
        print(f"✓ Python版本: {sys.version}")
        print(f"✓ NumPy版本: {numpy.__version__}")
        
        # 启动交互式模式
        interactive_mode()
        
        return 0
        
    except KeyboardInterrupt:
        print("\n程序被用户中断")
        return 0
    except Exception as e:
        print(f"\n程序启动失败: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())