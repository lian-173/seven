#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
测试音频文件加载修复效果
"""

import sys
import os
import time
import tempfile
import numpy as np

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入修复后的类
from voice_clone_app import MelSpectrogramGenerator

class AudioFixTester:
    """音频修复测试器"""
    def __init__(self):
        self.generator = MelSpectrogramGenerator()
        self.audio_dir = "audio_files"
        
    def test_all_audio_files(self):
        """测试所有音频文件"""
        print("=== 开始测试音频文件加载修复效果 ===\n")
        
        if not os.path.exists(self.audio_dir):
            print(f"音频目录不存在: {self.audio_dir}")
            return
        
        # 获取所有音频文件
        audio_files = []
        for ext in ['.wav', '.mp3', '.flac', '.ogg', '.aac', '.m4a']:
            files = [f for f in os.listdir(self.audio_dir) if f.endswith(ext)]
            audio_files.extend(files)
        
        if not audio_files:
            print(f"没有找到音频文件在目录: {self.audio_dir}")
            return
        
        print(f"找到 {len(audio_files)} 个音频文件\n")
        
        # 测试每个文件
        results = []
        for i, filename in enumerate(audio_files, 1):
            file_path = os.path.join(self.audio_dir, filename)
            print(f"[{i}/{len(audio_files)}] 测试文件: {filename}")
            
            try:
                start_time = time.time()
                mel_data = self.generator.generate(file_path)
                end_time = time.time()
                
                if mel_data:
                    status = "成功"
                    shape = mel_data['mel_spectrogram_db'].shape
                    sample_rate = mel_data['sample_rate']
                    print(f"  ✓ 成功生成频谱图，形状: {shape}, 采样率: {sample_rate}")
                    print(f"  ✓ 处理时间: {end_time - start_time:.2f} 秒")
                else:
                    status = "失败"
                    shape = None
                    sample_rate = None
                    print(f"  ✗ 无法生成频谱图")
                
                results.append({
                    'filename': filename,
                    'status': status,
                    'shape': shape,
                    'sample_rate': sample_rate,
                    'time': end_time - start_time
                })
                
            except Exception as e:
                print(f"  ✗ 测试过程中出错: {e}")
                results.append({
                    'filename': filename,
                    'status': '异常',
                    'error': str(e)
                })
            
            print()
        
        # 生成测试报告
        self.generate_report(results)
    
    def test_mock_spectrogram(self):
        """测试模拟频谱图生成"""
        print("=== 测试模拟频谱图生成 ===\n")
        
        try:
            # 创建一个临时文件作为测试
            temp_file = os.path.join(tempfile.gettempdir(), "test_mock.txt")
            with open(temp_file, 'w') as f:
                f.write("This is a test file to simulate audio")
            
            print(f"测试文件: {temp_file}")
            mel_data = self.generator._create_mock_spectrogram(temp_file)
            
            if mel_data:
                print(f"✓ 成功生成模拟频谱图")
                print(f"  形状: {mel_data['mel_spectrogram_db'].shape}")
                print(f"  采样率: {mel_data['sample_rate']}")
                
                # 验证数据合理性
                db_values = mel_data['mel_spectrogram_db']
                print(f"  数据范围: {np.min(db_values):.1f} dB 到 {np.max(db_values):.1f} dB")
                print(f"  数据类型: {db_values.dtype}")
            else:
                print("✗ 生成模拟频谱图失败")
                
        except Exception as e:
            print(f"✗ 测试模拟频谱图时出错: {e}")
        
        print()
    
    def generate_report(self, results):
        """生成测试报告"""
        print("=== 测试报告 ===")
        print(f"测试文件总数: {len(results)}")
        
        # 统计结果
        success_count = sum(1 for r in results if r['status'] == '成功')
        failed_count = sum(1 for r in results if r['status'] == '失败')
        error_count = sum(1 for r in results if r['status'] == '异常')
        
        print(f"成功: {success_count} ({success_count/len(results)*100:.1f}%)")
        print(f"失败: {failed_count} ({failed_count/len(results)*100:.1f}%)")
        print(f"异常: {error_count} ({error_count/len(results)*100:.1f}%)")
        
        if success_count > 0:
            avg_time = sum(r['time'] for r in results if 'time' in r) / success_count
            print(f"平均处理时间: {avg_time:.2f} 秒")
        
        # 显示详细结果
        print("\n详细结果:")
        for result in results:
            print(f"  {result['filename']}: {result['status']}", end='')
            if result['status'] == '成功':
                print(f" (形状: {result['shape']}, 采样率: {result['sample_rate']})")
            elif result['status'] == '异常' and 'error' in result:
                print(f" - {result['error'][:50]}...")
            else:
                print()
    
    def test_file_header(self):
        """测试文件头验证功能"""
        print("=== 测试文件头验证 ===")
        
        test_cases = [
            ('test.wav', b'RIFF....WAVE'),
            ('test.mp3', b'ID3....'),
            ('test.flac', b'fLaC....'),
            ('invalid.wav', b'INVALID'),
        ]
        
        for filename, header in test_cases:
            temp_file = os.path.join(tempfile.gettempdir(), filename)
            try:
                with open(temp_file, 'wb') as f:
                    f.write(header)
                    f.write(b'\x00' * 100)  # 添加一些数据
                
                print(f"测试文件: {filename}")
                mel_data = self.generator.generate(temp_file)
                
                if mel_data:
                    print(f"  ✓ 处理结果: {mel_data['mel_spectrogram_db'].shape}")
                else:
                    print(f"  ✗ 无法处理")
                    
            except Exception as e:
                print(f"  ✗ 测试失败: {e}")
            finally:
                try:
                    os.remove(temp_file)
                except:
                    pass
            print()

def main():
    """主函数"""
    tester = AudioFixTester()
    
    # 运行所有测试
    tester.test_all_audio_files()
    tester.test_mock_spectrogram()
    tester.test_file_header()
    
    print("=== 测试完成 ===")

if __name__ == "__main__":
    main()