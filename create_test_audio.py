#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
创建测试音频文件
"""

import wave
import numpy as np
import os

def create_test_audio(file_path, duration=3, sample_rate=16000):
    """创建一个简单的测试音频文件
    
    Args:
        file_path: 输出文件路径
        duration: 音频时长（秒）
        sample_rate: 采样率
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # 创建一个简单的正弦波音频
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    # 混合几个频率的正弦波
    audio = np.zeros_like(t)
    
    # 基频 440Hz (A4)
    audio += 0.5 * np.sin(2 * np.pi * 440 * t)
    
    # 加入一些泛音
    audio += 0.2 * np.sin(2 * np.pi * 880 * t)  # 2倍频
    audio += 0.1 * np.sin(2 * np.pi * 1320 * t)  # 3倍频
    
    # 添加一些噪声使其更自然
    audio += 0.05 * np.random.randn(len(t))
    
    # 应用包络使其有起始和结束
    envelope = np.ones_like(t)
    attack = int(sample_rate * 0.1)  # 100ms起音
    release = int(sample_rate * 0.3)  # 300ms释音
    
    # 起音
    for i in range(attack):
        envelope[i] = i / attack
    
    # 释音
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
        wf.setnchannels(1)  # 单声道
        wf.setsampwidth(2)  # 16位
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())
    
    print(f"测试音频文件已创建: {file_path}")
    print(f"时长: {duration}秒, 采样率: {sample_rate}Hz")

if __name__ == "__main__":
    # 创建参考音频文件
    create_test_audio("audio_files/reference_voice.wav", duration=5)
    
    # 创建另一个测试音频文件
    create_test_audio("audio_files/test_voice.wav", duration=3)
    
    print("所有测试音频文件创建完成！")