#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
测试增强后的梅尔频谱图功能
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PyQt6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget
from PyQt6.QtCore import Qt

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入增强后的SpectrogramWidget
from voice_clone_app import SpectrogramWidget, MelSpectrogramGenerator

class TestWindow(QMainWindow):
    """测试窗口"""
    def __init__(self):
        super().__init__()
        self.setWindowTitle("梅尔频谱图增强功能测试")
        self.setGeometry(100, 100, 1000, 800)
        
        # 创建主布局
        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)
        
        # 创建增强后的频谱图组件
        self.spectrogram_widget = SpectrogramWidget(width=10, height=6, dpi=150)
        main_layout.addWidget(self.spectrogram_widget)
        
        self.setCentralWidget(main_widget)
        
        # 生成测试数据
        self.generate_test_data()
        
    def generate_test_data(self):
        """生成测试数据"""
        try:
            # 创建梅尔频谱生成器
            generator = MelSpectrogramGenerator()
            
            # 检查是否有测试音频文件
            audio_files_dir = "audio_files"
            if os.path.exists(audio_files_dir):
                audio_files = [f for f in os.listdir(audio_files_dir) if f.endswith(('.wav', '.mp3', '.flac', '.ogg'))]
                if audio_files:
                    # 使用第一个音频文件
                    test_audio_path = os.path.join(audio_files_dir, audio_files[0])
                    print(f"使用测试音频文件: {test_audio_path}")
                    
                    # 生成梅尔频谱
                    mel_data = generator.generate(test_audio_path)
                    if mel_data:
                        print("成功生成梅尔频谱数据")
                        print(f"梅尔频谱形状: {mel_data['mel_spectrogram_db'].shape}")
                        print(f"采样率: {mel_data['sample_rate']}")
                        print(f"跳长: {mel_data['hop_length']}")
                        
                        # 显示频谱图
                        self.spectrogram_widget.update_spectrogram(mel_data)
                        return
            
            # 如果没有音频文件，生成模拟数据
            print("没有找到音频文件，生成模拟数据...")
            sample_rate = 44100
            hop_length = 512
            n_mels = 128
            time_steps = 200
            
            # 生成模拟的梅尔频谱数据
            mel_db = np.random.randn(n_mels, time_steps) * 20 - 40
            
            # 创建模拟数据字典
            mel_data = {
                'mel_spectrogram': 10 ** (mel_db / 20),
                'mel_spectrogram_db': mel_db,
                'sample_rate': sample_rate,
                'hop_length': hop_length
            }
            
            print("成功生成模拟梅尔频谱数据")
            print(f"梅尔频谱形状: {mel_data['mel_spectrogram_db'].shape}")
            
            # 显示频谱图
            self.spectrogram_widget.update_spectrogram(mel_data)
            
        except Exception as e:
            print(f"生成测试数据时出错: {e}")
            import traceback
            traceback.print_exc()

def main():
    """主函数"""
    app = QApplication(sys.argv)
    
    # 设置应用样式
    app.setStyle("Fusion")
    
    # 创建测试窗口
    window = TestWindow()
    window.show()
    
    # 运行应用
    sys.exit(app.exec())

if __name__ == "__main__":
    main()