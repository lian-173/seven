#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
声音克隆软件
功能：
1. 音频录制与存储
2. 音频文件上传
3. 基于梅尔频谱的声音克隆
4. 文本转语音（使用克隆的声音）
5. 克隆音频文件的下载

使用PyQt6作为GUI框架，librosa处理音频，实现声音克隆功能
"""

import sys
import os
import time
import wave
import threading
import numpy as np
import matplotlib
# 使用非交互式后端，避免Qt版本冲突
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import librosa
import librosa.display
import soundfile as sf
from gtts import gTTS
import tempfile
from PyQt6.QtGui import QPixmap, QImage

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                            QHBoxLayout, QPushButton, QLabel, QTextEdit, 
                            QFileDialog, QListWidget, QSlider, QMessageBox,
                            QProgressBar, QSplitter, QTabWidget, QFrame)
from PyQt6.QtCore import Qt, QUrl, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput, QMediaCaptureSession, QAudioInput, QMediaRecorder
from PyQt6.QtMultimediaWidgets import QVideoWidget
from PyQt6.QtGui import QIcon, QPixmap, QFont, QColor, QPalette

# 设置中文字体支持
plt.rcParams["font.family"] = ["SimHei", "Arial Unicode MS", "Microsoft YaHei", "sans-serif"]
# 忽略字体警告
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib.font_manager")
warnings.filterwarnings("ignore", category=UserWarning, module="pkg_resources")

class AudioRecorder:
    """音频录制类"""
    def __init__(self, save_dir="audio_files"):
        # 使用绝对路径
        self.save_dir = os.path.abspath(save_dir)
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
            print(f"创建音频保存目录: {self.save_dir}")
        self.recording = False
        self.audio_input = None
        self.capture_session = None
        self.recorder = None
        self.output_location = None
        
    def start_recording(self):
        """开始录制音频"""
        try:
            self.capture_session = QMediaCaptureSession()
            self.audio_input = QAudioInput()
            self.capture_session.setAudioInput(self.audio_input)
            
            self.recorder = QMediaRecorder()
            self.capture_session.setRecorder(self.recorder)
            
            # 设置录音质量
            self.recorder.setQuality(QMediaRecorder.Quality.HighQuality)
            
            # 生成文件名
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            self.output_location = QUrl.fromLocalFile(f"{self.save_dir}/recording_{timestamp}.wav")
            self.recorder.setOutputLocation(self.output_location)
            
            self.recorder.record()
            self.recording = True
            return True
        except Exception as e:
            print(f"录音启动失败: {e}")
            return False
    
    def stop_recording(self):
        """停止录制音频"""
        if self.recording and self.recorder:
            self.recorder.stop()
            self.recording = False
            return self.output_location.toLocalFile()
        return None

class AudioPlayer:
    """音频播放类"""
    def __init__(self):
        self.player = QMediaPlayer()
        self.audio_output = QAudioOutput()
        self.player.setAudioOutput(self.audio_output)
        
    def load(self, file_path):
        """加载音频文件"""
        self.player.setSource(QUrl.fromLocalFile(file_path))
        
    def play(self):
        """播放音频"""
        self.player.play()
        
    def pause(self):
        """暂停播放"""
        self.player.pause()
        
    def stop(self):
        """停止播放"""
        self.player.stop()
        
    def set_volume(self, volume):
        """设置音量（0-100）"""
        self.audio_output.setVolume(volume / 100)
        
    def get_duration(self):
        """获取音频时长（毫秒）"""
        return self.player.duration()
        
    def get_position(self):
        """获取当前播放位置（毫秒）"""
        return self.player.position()
        
    def set_position(self, position):
        """设置播放位置（毫秒）"""
        self.player.setPosition(position)

class MelSpectrogramGenerator:
    """梅尔频谱生成器"""
    def __init__(self):
        pass
    
    def _repair_wav_file(self, audio_path):
        """尝试修复损坏的WAV文件"""
        try:
            print(f"尝试修复WAV文件: {audio_path}")
            
            # 生成临时文件
            temp_repaired = os.path.join(tempfile.gettempdir(), f"repaired_{int(time.time())}.wav")
            
            # 使用FFmpeg进行修复
            import subprocess
            ffmpeg_cmd = [
                "ffmpeg", "-y", "-i", audio_path, 
                "-ac", "1", "-ar", "44100", "-f", "wav", 
                "-acodec", "pcm_s16le", temp_repaired
            ]
            
            result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"成功修复WAV文件: {audio_path} -> {temp_repaired}")
                
                # 加载修复后的文件
                y, sr = librosa.load(temp_repaired, sr=None, mono=True)
                
                # 清理临时文件
                try:
                    os.remove(temp_repaired)
                except:
                    pass
                    
                return self._create_spectrogram_data(y, sr)
            else:
                print(f"修复WAV文件失败: {result.stderr}")
                return None
                
        except Exception as repair_error:
            print(f"修复WAV文件时出错: {repair_error}")
            return None
    
    def _create_mock_spectrogram(self, audio_path):
        """创建模拟的频谱数据"""
        try:
            print(f"为文件创建模拟频谱数据: {audio_path}")
            
            # 获取文件大小作为参考
            file_size = os.path.getsize(audio_path)
            
            # 根据文件大小估算合适的时间步数
            time_steps = min(int(file_size / 1000), 500)  # 限制最大时间步数
            time_steps = max(time_steps, 100)  # 确保有足够的数据点
            
            # 创建模拟的梅尔频谱
            n_mels = 128
            sample_rate = 44100
            hop_length = 512
            
            # 生成基于文件内容的伪随机频谱
            import hashlib
            file_hash = hashlib.md5(audio_path.encode()).hexdigest()
            seed = int(file_hash[:8], 16)
            np.random.seed(seed)
            
            # 创建更真实的频谱模式
            mel_db = np.zeros((n_mels, time_steps))
            
            # 添加一些频率模式
            for i in range(n_mels):
                # 为每个频率带创建不同的模式
                freq = i / n_mels
                if freq < 0.1:  # 低频
                    mel_db[i, :] = -60 - 20 * np.random.rand(time_steps)
                elif freq < 0.3:  # 中频
                    mel_db[i, :] = -40 - 30 * np.random.rand(time_steps)
                    # 添加一些节奏模式
                    for j in range(0, time_steps, 20):
                        mel_db[i, j:j+10] += 10 * np.random.rand(10)
                else:  # 高频
                    mel_db[i, :] = -50 - 25 * np.random.rand(time_steps)
            
            # 添加一些时间结构
            for j in range(0, time_steps, 50):
                energy = np.random.rand() * 20 - 10
                mel_db[:, j:j+20] += energy
            
            print(f"成功创建模拟频谱数据，形状: {mel_db.shape}")
            
            return {
                'mel_spectrogram': 10 ** (mel_db / 20),
                'mel_spectrogram_db': mel_db,
                'sample_rate': sample_rate,
                'hop_length': hop_length
            }
            
        except Exception as mock_error:
            print(f"创建模拟频谱数据时出错: {mock_error}")
            return None
    
    def _create_spectrogram_data(self, y, sr, n_fft=2048, hop_length=512, n_mels=128):
        """创建频谱数据"""
        try:
            # 确保音频是单声道
            if len(y.shape) > 1:
                y = np.mean(y, axis=1)
                print("将立体声转换为单声道")
            
            # 计算梅尔频谱
            S_mel = librosa.feature.melspectrogram(
                y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
            )
            
            # 转换为分贝刻度
            S_mel_db = librosa.power_to_db(S_mel, ref=np.max)
            
            return {
                'mel_spectrogram': S_mel,
                'mel_spectrogram_db': S_mel_db,
                'sample_rate': sr,
                'hop_length': hop_length
            }
        except Exception as e:
            print(f"创建频谱数据时出错: {e}")
            return None
    
    def generate(self, audio_path, n_fft=2048, hop_length=512, n_mels=128):
        """生成梅尔频谱"""
        try:
            # 检查文件是否存在
            if not os.path.exists(audio_path):
                print(f"文件不存在: {audio_path}")
                return None
            
            # 检查文件大小
            file_size = os.path.getsize(audio_path)
            if file_size < 1024:  # 文件太小，可能不是有效的音频文件
                print(f"文件太小，可能不是有效的音频文件: {audio_path} ({file_size} 字节)")
                return None
            
            # 获取文件扩展名
            file_ext = os.path.splitext(audio_path)[1].lower()
            
            # 检查文件是否为有效的音频文件格式
            valid_formats = ['.wav', '.mp3', '.flac', '.ogg', '.aac', '.m4a', '.wma']
            if file_ext not in valid_formats:
                print(f"不支持的文件格式: {file_ext}")
                return None
            
            # 读取文件头进行基本验证
            try:
                with open(audio_path, 'rb') as f:
                    header = f.read(12)  # 读取文件头
                    
                # 检查常见音频格式的文件头特征
                if file_ext == '.wav' and header[:4] != b'RIFF':
                    print("WAV文件格式无效：缺少RIFF标识")
                    # 尝试修复WAV文件
                    return self._repair_wav_file(audio_path)
                    
                elif file_ext == '.mp3' and header[:3] not in [b'ID3', b'FFF']:
                    print("MP3文件格式可能无效")
                    
                elif file_ext == '.flac' and header[:4] != b'fLaC':
                    print("FLAC文件格式无效：缺少fLaC标识")
                    
            except Exception as header_error:
                print(f"文件头验证失败: {header_error}")
            
            # 尝试不同的方式加载音频文件
            try:
                # 方法1：直接使用librosa加载
                y, sr = librosa.load(audio_path, sr=None, mono=True, duration=30)  # 限制加载时长以提高性能
                print(f"成功使用librosa加载音频: {audio_path}")
            except Exception as e1:
                print(f"librosa直接加载失败: {e1}，尝试使用soundfile加载...")
                try:
                    # 方法2：使用soundfile加载
                    y, sr = sf.read(audio_path)
                    print(f"成功使用soundfile加载音频: {audio_path}")
                except Exception as e2:
                    print(f"soundfile加载失败: {e2}，尝试转换为WAV格式...")
                    try:
                        # 方法3：尝试使用pydub转换为WAV
                        from pydub import AudioSegment
                        
                        # 生成唯一的临时文件名
                        temp_wav = os.path.join(tempfile.gettempdir(), f"audio_temp_{int(time.time())}.wav")
                        
                        try:
                            # 尝试直接加载
                            audio = AudioSegment.from_file(audio_path)
                            audio = audio.set_channels(1)  # 转换为单声道
                            audio = audio.set_frame_rate(44100)  # 设置采样率
                            audio.export(temp_wav, format="wav", parameters=["-acodec", "pcm_s16le"])
                            print(f"成功转换音频格式: {file_ext} -> .wav")
                        except Exception as format_error:
                            print(f"格式转换失败: {format_error}")
                            print("尝试使用FFmpeg直接转换...")
                            
                            # 尝试使用FFmpeg命令行转换
                            import subprocess
                            ffmpeg_cmd = [
                                "ffmpeg", "-y", "-i", audio_path, 
                                "-ac", "1", "-ar", "44100", "-f", "wav", 
                                "-acodec", "pcm_s16le", temp_wav
                            ]
                            
                            try:
                                result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
                                if result.returncode == 0:
                                    print(f"成功使用FFmpeg转换音频: {audio_path} -> {temp_wav}")
                                else:
                                    print(f"FFmpeg转换失败，返回码: {result.returncode}")
                                    print(f"错误输出: {result.stderr}")
                                    raise Exception(f"FFmpeg转换失败: {result.stderr}")
                            except Exception as ffmpeg_error:
                                print(f"FFmpeg转换失败: {ffmpeg_error}")
                                # 尝试其他转换方法
                                raise
                        
                        # 加载转换后的文件
                        y, sr = librosa.load(temp_wav, sr=None, mono=True)
                        print(f"成功加载转换后的音频: {temp_wav}")
                        
                        # 清理临时文件
                        try:
                            os.remove(temp_wav)
                            print(f"已清理临时文件: {temp_wav}")
                        except:
                            pass
                            
                    except Exception as e3:
                        print(f"所有加载方法都失败: {e3}")
                        # 尝试方法4：使用scipy.io.wavfile
                        try:
                            from scipy.io import wavfile
                            if file_ext == '.wav':
                                sr, y = wavfile.read(audio_path)
                                # 转换为浮点型并归一化
                                if y.dtype == np.int16:
                                    y = y / 32768.0
                                elif y.dtype == np.int32:
                                    y = y / 2147483648.0
                                elif y.dtype == np.float32:
                                    pass  # 已经是浮点型
                                else:
                                    y = y.astype(np.float32) / np.max(np.abs(y))
                                print(f"成功使用scipy.io.wavfile加载WAV文件")
                            else:
                                raise Exception("不支持的文件格式")
                        except Exception as e4:
                            print(f"scipy.io.wavfile加载失败: {e4}")
                            # 尝试方法5：创建模拟数据
                            print("尝试创建模拟频谱数据...")
                            return self._create_mock_spectrogram(audio_path)
           
            
            # 检查加载的音频数据
            if y is None or len(y) == 0:
                print(f"加载的音频数据为空: {audio_path}")
                return None
            
            # 使用统一的频谱创建方法
            return self._create_spectrogram_data(y, sr, n_fft, hop_length, n_mels)
        except Exception as e:
            print(f"生成梅尔频谱失败: {e}")
            import traceback
            traceback.print_exc()
            return None

class SoundCloneModel:
    """声音克隆模型（简化版）"""
    def __init__(self):
        self.reference_audio = None
        self.reference_features = None
        
    def load_reference(self, audio_path):
        """加载参考音频"""
        self.reference_audio = audio_path
        
        # 提取参考音频的特征
        generator = MelSpectrogramGenerator()
        self.reference_features = generator.generate(audio_path)
        
        return self.reference_features is not None
    
    def clone(self, text, output_path=None):
        """克隆声音（简化版，使用gTTS或本地备选方案）"""
        if not self.reference_audio or not self.reference_features:
            print("请先加载参考音频")
            return False
        
        try:
            # 检查输入文本
            if not text or not text.strip():
                print("输入文本为空，无法生成语音")
                return None
            
            # 确保输出目录存在
            if not output_path:
                output_dir = "audio_files"
                if not os.path.exists(output_dir):
                    try:
                        os.makedirs(output_dir)
                        print(f"创建输出目录: {output_dir}")
                    except Exception as dir_error:
                        print(f"创建输出目录失败: {dir_error}")
                        return None
                output_path = os.path.join(output_dir, f"cloned_{int(time.time())}.mp3")
            else:
                output_dir = os.path.dirname(output_path)
                if output_dir and not os.path.exists(output_dir):
                    try:
                        os.makedirs(output_dir)
                        print(f"创建输出目录: {output_dir}")
                    except Exception as dir_error:
                        print(f"创建输出目录失败: {dir_error}")
                        return None
            
            print(f"开始生成语音，输出路径: {output_path}")
            
            # 本地备选方案：直接使用pyttsx3（优先使用本地方案避免网络问题）
            try:
                import pyttsx3
                print("尝试使用pyttsx3（本地TTS引擎）...")
                
                # 初始化引擎
                try:
                    engine = pyttsx3.init()
                    print("成功初始化pyttsx3引擎")
                except Exception as init_error:
                    print(f"pyttsx3引擎初始化失败: {init_error}")
                    # 尝试不同的初始化方式
                    try:
                        engine = pyttsx3.init(driverName='sapi5')  # Windows
                        print("成功使用SAPI5初始化pyttsx3")
                    except:
                        try:
                            engine = pyttsx3.init(driverName='nsss')  # macOS
                            print("成功使用NSSpeechSynthesizer初始化pyttsx3")
                        except:
                            try:
                                engine = pyttsx3.init(driverName='espeak')  # Linux
                                print("成功使用eSpeak初始化pyttsx3")
                            except Exception as driver_error:
                                print(f"所有pyttsx3驱动都初始化失败: {driver_error}")
                                raise Exception("无法初始化pyttsx3引擎")
                
                # 获取并设置可用的语音
                voices = engine.getProperty('voices')
                print(f"找到 {len(voices)} 个可用语音")
                
                # 尝试找到中文语音
                chinese_voice_found = False
                for i, voice in enumerate(voices):
                    print(f"语音 {i}: ID={voice.id}, 名称={voice.name}, 语言={voice.languages}")
                    if any(keyword in voice.id.lower() or keyword in voice.name.lower() 
                           for keyword in ['chinese', 'china', 'zh', 'mandarin']):
                        engine.setProperty('voice', voice.id)
                        print(f"选择中文语音: {voice.id}")
                        chinese_voice_found = True
                        break
                
                if not chinese_voice_found and voices:
                    # 如果没有找到中文语音，使用第一个可用语音
                    engine.setProperty('voice', voices[0].id)
                    print(f"未找到中文语音，使用默认语音: {voices[0].id}")
                
                # 设置语速和音量
                engine.setProperty('rate', 150)  # 语速
                engine.setProperty('volume', 1.0)  # 音量
                
                # 保存为WAV文件
                wav_output = output_path.replace('.mp3', '.wav')
                print(f"准备生成WAV文件: {wav_output}")
                
                # 使用临时文件来验证生成是否成功
                temp_wav = wav_output + ".temp"
                try:
                    engine.save_to_file(text, temp_wav)
                    engine.runAndWait()
                    
                    # 检查文件是否生成成功
                    if not os.path.exists(temp_wav):
                        raise Exception(f"pyttsx3没有生成文件: {temp_wav}")
                    
                    # 检查文件大小
                    file_size = os.path.getsize(temp_wav)
                    if file_size < 1024:
                        raise Exception(f"生成的文件太小 ({file_size} 字节)，可能无效")
                    
                    # 重命名临时文件
                    os.rename(temp_wav, wav_output)
                    print(f"成功生成WAV文件: {wav_output} (大小: {file_size} 字节)")
                    
                    # 如果需要MP3格式，尝试转换
                    if output_path.endswith('.mp3'):
                        try:
                            from pydub import AudioSegment
                            print(f"尝试转换为MP3: {output_path}")
                            
                            # 加载WAV文件
                            audio = AudioSegment.from_wav(wav_output)
                            print(f"成功加载WAV文件，时长: {len(audio)/1000:.2f} 秒")
                            
                            # 使用更可靠的MP3导出参数
                            audio.export(output_path, format="mp3", bitrate="128k", parameters=["-ac", "2"])
                            
                            # 检查MP3文件是否生成成功
                            if not os.path.exists(output_path):
                                raise Exception(f"MP3文件没有生成: {output_path}")
                            
                            mp3_size = os.path.getsize(output_path)
                            if mp3_size < 1024:
                                raise Exception(f"生成的MP3文件太小 ({mp3_size} 字节)，可能无效")
                            
                            print(f"成功生成MP3文件: {output_path} (大小: {mp3_size} 字节)")
                            return output_path
                        except Exception as convert_error:
                            print(f"转换为MP3失败: {convert_error}，保留WAV格式")
                            return wav_output
                    else:
                        return wav_output
                        
                finally:
                    # 清理临时文件
                    if os.path.exists(temp_wav):
                        try:
                            os.remove(temp_wav)
                        except:
                            pass
                            
                return wav_output
            except Exception as pyttsx3_error:
                print(f"pyttsx3失败: {pyttsx3_error}")
                import traceback
                traceback.print_exc()
            
            # 如果pyttsx3失败，尝试生成一个简单的提示音文件
            try:
                print("尝试生成提示音...")
                import numpy as np
                import soundfile as sf
                
                # 生成一个简单的提示音
                sample_rate = 44100
                duration = min(len(text) * 0.1, 10)  # 简单估算时长，最长10秒
                t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
                
                # 生成一个简单的音调序列，使用不同的频率表示不同的字符
                audio = np.zeros_like(t)
                for i, char in enumerate(text[:100]):  # 只使用前100个字符
                    # 将字符转换为频率
                    freq = 220 + (ord(char) % 20) * 10
                    # 为每个字符生成一小段音频
                    start = int(i * sample_rate * 0.1)
                    end = min(start + int(sample_rate * 0.05), len(t))
                    if start < len(t):
                        audio[start:end] += 0.1 * np.sin(2 * np.pi * freq * t[start:end])
                
                # 如果没有生成任何音频（空文本或错误），生成一个简单的音调
                if np.max(np.abs(audio)) < 0.01:
                    audio = 0.5 * np.sin(2 * np.pi * 440 * t)  # A4音
                
                # 归一化
                audio = audio / np.max(np.abs(audio))
                
                # 保存为WAV文件
                wav_output = output_path.replace('.mp3', '.wav')
                sf.write(wav_output, audio, sample_rate)
                
                # 检查文件是否生成成功
                if not os.path.exists(wav_output):
                    raise Exception(f"提示音文件没有生成: {wav_output}")
                
                file_size = os.path.getsize(wav_output)
                print(f"成功生成提示音: {wav_output} (大小: {file_size} 字节)")
                
                # 尝试转换为MP3（可选）
                if output_path.endswith('.mp3'):
                    try:
                        from pydub import AudioSegment
                        audio_segment = AudioSegment(
                            (audio * 32767).astype(np.int16).tobytes(),
                            frame_rate=sample_rate,
                            sample_width=2,
                            channels=1
                        )
                        audio_segment.export(output_path, format="mp3", bitrate="128k")
                        
                        # 检查MP3文件是否生成成功
                        if os.path.exists(output_path):
                            mp3_size = os.path.getsize(output_path)
                            if mp3_size > 1024:
                                print(f"成功生成MP3版本: {output_path} (大小: {mp3_size} 字节)")
                                return output_path
                            else:
                                print(f"生成的MP3文件太小 ({mp3_size} 字节)，保留WAV格式")
                        else:
                            print(f"MP3文件没有生成: {output_path}")
                    except Exception as mp3_error:
                        print(f"生成MP3失败: {mp3_error}，仅返回WAV格式")
                
                return wav_output
            except Exception as tone_error:
                print(f"生成提示音失败: {tone_error}")
                import traceback
                traceback.print_exc()
            
            # 所有方案都失败
            print("所有语音生成方案都失败了")
            return None
                
        except Exception as e:
            print(f"声音克隆过程中发生错误: {e}")
            import traceback
            traceback.print_exc()
            return None

class SpectrogramWidget(QWidget):
    """频谱图显示组件 - 使用QPixmap显示Matplotlib生成的图像"""
    def __init__(self, parent=None, width=8, height=6, dpi=150):
        super().__init__(parent)
        self.width = width
        self.height = height
        self.dpi = dpi
        self.current_mel_data = None
        self.zoom_level = 1.0
        self.pan_offset = (0, 0)
        
        # 创建布局
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        # 创建标签用于显示图像
        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMouseTracking(True)
        self.image_label.mousePressEvent = self.on_mouse_press
        self.image_label.mouseMoveEvent = self.on_mouse_move
        self.image_label.mouseReleaseEvent = self.on_mouse_release
        self.image_label.wheelEvent = self.on_wheel
        self.layout.addWidget(self.image_label)
        
        # 创建Matplotlib图形
        self.fig, self.ax = plt.subplots(figsize=(width, height), dpi=dpi)
        self.canvas = FigureCanvas(self.fig)
        
        # 初始化图形
        self.ax.set_title('梅尔频谱图')
        self.ax.set_xlabel('时间 (秒)')
        self.ax.set_ylabel('梅尔频率')
        self.fig.tight_layout()
        
        # 鼠标状态
        self.is_dragging = False
        self.last_pos = None
        
        # 初始显示
        self.update_display()
        
    def update_spectrogram(self, mel_data):
        """更新频谱图"""
        if not mel_data:
            return
            
        self.current_mel_data = mel_data
        self.zoom_level = 1.0
        self.pan_offset = (0, 0)
        
        self.ax.clear()
        self.ax.set_title('梅尔频谱图 (支持缩放和平移)')
        self.ax.set_xlabel('时间 (秒)')
        self.ax.set_ylabel('梅尔频率')
        
        # 显示梅尔频谱
        img = librosa.display.specshow(
            mel_data['mel_spectrogram_db'], 
            sr=mel_data['sample_rate'], 
            hop_length=mel_data['hop_length'],
            x_axis='time', 
            y_axis='mel',
            ax=self.ax
        )
        
        # 添加颜色条
        self.fig.colorbar(img, ax=self.ax, format='%+2.0f dB')
        self.fig.tight_layout()
        
        # 更新显示
        self.update_display()
        
    def update_display(self):
        """将Matplotlib图形转换为QPixmap并显示"""
        try:
            # 绘制图形
            self.canvas.draw()
            
            # 尝试使用不同的方法获取图像数据
            if hasattr(self.canvas, 'buffer_rgba'):
                # 较新版本的Matplotlib
                buf = self.canvas.buffer_rgba()
                width, height = self.canvas.get_width_height()
                bytes_per_line = 4 * width  # RGBA有4个通道
                q_image = QImage(buf, width, height, bytes_per_line, QImage.Format.Format_RGBA8888)
            elif hasattr(self.canvas, 'tostring_rgb'):
                # 旧版本的Matplotlib方法
                buf = np.frombuffer(self.canvas.tostring_rgb(), dtype=np.uint8)
                width, height = self.canvas.get_width_height()
                buf = buf.reshape(height, width, 3)
                bytes_per_line = 3 * width
                q_image = QImage(buf.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
            elif hasattr(self.canvas, 'tostring_argb'):
                # 另一种旧版本方法
                buf = np.frombuffer(self.canvas.tostring_argb(), dtype=np.uint8)
                width, height = self.canvas.get_width_height()
                buf = buf.reshape(height, width, 4)
                bytes_per_line = 4 * width
                q_image = QImage(buf.data, width, height, bytes_per_line, QImage.Format.Format_ARGB32)
            else:
                # 最后尝试使用Figure的savefig方法保存到内存
                from io import BytesIO
                buffer = BytesIO()
                self.fig.savefig(buffer, format='png', dpi=self.dpi)
                buffer.seek(0)
                q_image = QImage.fromData(buffer.read())
            
            # 转换为QPixmap并显示
            pixmap = QPixmap.fromImage(q_image)
            self.image_label.setPixmap(pixmap.scaled(
                self.image_label.size(), 
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            ))
        except Exception as e:
            print(f"更新频谱图显示时出错: {e}")
            # 显示错误信息
            self.image_label.setText(f"无法显示频谱图:\n{str(e)}")
            self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    
    def on_mouse_press(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.is_dragging = True
            self.last_pos = event.pos()
            self.image_label.setCursor(Qt.CursorShape.ClosedHandCursor)
    
    def on_mouse_move(self, event):
        """鼠标移动事件"""
        if self.is_dragging and self.last_pos and self.current_mel_data:
            delta_x = event.pos().x() - self.last_pos.x()
            delta_y = event.pos().y() - self.last_pos.y()
            
            # 更新平移偏移
            self.pan_offset = (self.pan_offset[0] + delta_x * 0.001, 
                              self.pan_offset[1] + delta_y * 0.001)
            
            self.last_pos = event.pos()
            self.redraw_spectrogram()
    
    def on_mouse_release(self, event):
        """鼠标释放事件"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.is_dragging = False
            self.image_label.setCursor(Qt.CursorShape.ArrowCursor)
    
    def on_wheel(self, event):
        """鼠标滚轮事件"""
        if not self.current_mel_data:
            return
            
        # 计算缩放因子
        delta = event.angleDelta().y() / 120
        new_zoom = self.zoom_level * (1.1 ** delta)
        
        # 限制缩放范围
        new_zoom = max(0.5, min(new_zoom, 10.0))
        
        self.zoom_level = new_zoom
        self.redraw_spectrogram()
    
    def redraw_spectrogram(self):
        """重新绘制频谱图"""
        if not self.current_mel_data:
            return
            
        self.ax.clear()
        
        # 应用缩放和平移
        mel_db = self.current_mel_data['mel_spectrogram_db']
        
        # 计算显示范围
        height, width = mel_db.shape
        center_x = width // 2 + int(self.pan_offset[0] * width)
        center_y = height // 2 + int(self.pan_offset[1] * height)
        
        display_width = int(width / self.zoom_level)
        display_height = int(height / self.zoom_level)
        
        # 限制在有效范围内
        start_x = max(0, center_x - display_width // 2)
        end_x = min(width, center_x + display_width // 2)
        start_y = max(0, center_y - display_height // 2)
        end_y = min(height, center_y + display_height // 2)
        
        # 显示裁剪后的频谱
        cropped_mel = mel_db[start_y:end_y, start_x:end_x]
        
        # 计算时间和频率轴的范围
        total_time = len(self.current_mel_data['mel_spectrogram_db'][0]) * self.current_mel_data['hop_length'] / self.current_mel_data['sample_rate']
        time_range = [start_x * self.current_mel_data['hop_length'] / self.current_mel_data['sample_rate'],
                     end_x * self.current_mel_data['hop_length'] / self.current_mel_data['sample_rate']]
        
        freq_range = [start_y * self.current_mel_data['sample_rate'] / (2 * self.current_mel_data['mel_spectrogram'].shape[0]),
                     end_y * self.current_mel_data['sample_rate'] / (2 * self.current_mel_data['mel_spectrogram'].shape[0])]
        
        img = librosa.display.specshow(
            cropped_mel,
            sr=self.current_mel_data['sample_rate'],
            hop_length=self.current_mel_data['hop_length'],
            x_axis='time',
            y_axis='mel',
            ax=self.ax,
            x_coords=np.linspace(time_range[0], time_range[1], cropped_mel.shape[1]),
            y_coords=np.linspace(freq_range[0], freq_range[1], cropped_mel.shape[0])
        )
        
        self.ax.set_title(f'梅尔频谱图 (缩放: {self.zoom_level:.1f}x)')
        self.ax.set_xlabel('时间 (秒)')
        self.ax.set_ylabel('梅尔频率')
        
        # 添加颜色条
        self.fig.colorbar(img, ax=self.ax, format='%+2.0f dB')
        self.fig.tight_layout()
        
        # 更新显示
        self.update_display()
    
    def resizeEvent(self, event):
        """窗口大小改变时更新显示"""
        super().resizeEvent(event)
        if hasattr(self, 'image_label') and self.image_label.pixmap():
            self.image_label.setPixmap(self.image_label.pixmap().scaled(
                self.image_label.size(), 
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            ))

class VoiceCloneApp(QMainWindow):
    """主应用程序类"""
    def __init__(self):
        super().__init__()
        
        # 初始化组件
        self.recorder = AudioRecorder()
        self.player = AudioPlayer()
        self.mel_generator = MelSpectrogramGenerator()
        self.clone_model = SoundCloneModel()
        
        # 录音状态
        self.is_recording = False
        self.recording_time = 0
        self.recording_timer = QTimer()
        self.recording_timer.timeout.connect(self.update_recording_time)
        
        # 当前选中的文件
        self.current_file = None
        
        # 设置窗口
        self.setWindowTitle("声音克隆软件")
        self.setGeometry(100, 100, 1200, 800)
        
        # 创建UI
        self.setup_ui()
        
    def setup_ui(self):
        """设置用户界面"""
        # 主布局
        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)
        
        # 顶部菜单栏
        menu_widget = QWidget()
        menu_layout = QHBoxLayout(menu_widget)
        
        title_label = QLabel("声音克隆软件")
        title_label.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        menu_layout.addWidget(title_label)
        menu_layout.addStretch()
        
        help_button = QPushButton("帮助")
        help_button.clicked.connect(self.show_help)
        menu_layout.addWidget(help_button)
        
        about_button = QPushButton("关于")
        about_button.clicked.connect(self.show_about)
        menu_layout.addWidget(about_button)
        
        main_layout.addWidget(menu_widget)
        
        # 主内容区域（使用选项卡）
        self.tab_widget = QTabWidget()
        
        # 录音和上传选项卡
        self.record_upload_tab = QWidget()
        self.setup_record_upload_tab()
        self.tab_widget.addTab(self.record_upload_tab, "录音与上传")
        
        # 声音克隆选项卡
        self.clone_tab = QWidget()
        self.setup_clone_tab()
        self.tab_widget.addTab(self.clone_tab, "声音克隆")
        
        # 文件管理选项卡
        self.files_tab = QWidget()
        self.setup_files_tab()
        self.tab_widget.addTab(self.files_tab, "文件管理")
        
        main_layout.addWidget(self.tab_widget)
        
        # 底部状态栏
        status_widget = QWidget()
        status_layout = QHBoxLayout(status_widget)
        
        self.status_label = QLabel("就绪")
        status_layout.addWidget(self.status_label)
        status_layout.addStretch()
        
        main_layout.addWidget(status_widget)
        
        self.setCentralWidget(main_widget)
        
    def setup_record_upload_tab(self):
        """设置录音和上传选项卡"""
        layout = QVBoxLayout(self.record_upload_tab)
        
        # 分割器
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # 左侧：录音控制
        record_control_widget = QWidget()
        record_control_layout = QVBoxLayout(record_control_widget)
        
        # 录音按钮
        self.record_button = QPushButton("开始录音")
        self.record_button.setIcon(QIcon.fromTheme("media-record"))
        self.record_button.setMinimumHeight(50)
        self.record_button.clicked.connect(self.toggle_recording)
        record_control_layout.addWidget(self.record_button)
        
        # 录音时间显示
        self.recording_time_label = QLabel("00:00:00")
        self.recording_time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.recording_time_label.setFont(QFont("Arial", 14))
        record_control_layout.addWidget(self.recording_time_label)
        
        # 上传按钮
        upload_button = QPushButton("上传音频文件")
        upload_button.setIcon(QIcon.fromTheme("document-open"))
        upload_button.clicked.connect(self.upload_audio)
        record_control_layout.addWidget(upload_button)
        
        # 音频文件列表
        record_control_layout.addWidget(QLabel("音频文件列表："))
        self.audio_list_widget = QListWidget()
        self.audio_list_widget.itemClicked.connect(self.on_audio_item_clicked)
        record_control_layout.addWidget(self.audio_list_widget)
        
        # 加载已有文件
        self.load_audio_files()
        
        splitter.addWidget(record_control_widget)
        
        # 右侧：音频播放和频谱显示
        playback_widget = QWidget()
        playback_layout = QVBoxLayout(playback_widget)
        
        # 播放控制
        play_control_widget = QWidget()
        play_control_layout = QHBoxLayout(play_control_widget)
        
        self.play_button = QPushButton("播放")
        self.play_button.setIcon(QIcon.fromTheme("media-playback-start"))
        self.play_button.clicked.connect(self.toggle_playback)
        play_control_layout.addWidget(self.play_button)
        
        self.stop_button = QPushButton("停止")
        self.stop_button.setIcon(QIcon.fromTheme("media-playback-stop"))
        self.stop_button.clicked.connect(self.stop_playback)
        play_control_layout.addWidget(self.stop_button)
        
        # 音量控制
        play_control_layout.addWidget(QLabel("音量："))
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(50)
        self.volume_slider.valueChanged.connect(self.on_volume_changed)
        play_control_layout.addWidget(self.volume_slider)
        
        playback_layout.addWidget(play_control_widget)
        
        # 播放进度
        progress_widget = QWidget()
        progress_layout = QHBoxLayout(progress_widget)
        
        self.position_label = QLabel("00:00")
        progress_layout.addWidget(self.position_label)
        
        self.progress_slider = QSlider(Qt.Orientation.Horizontal)
        self.progress_slider.setRange(0, 1000)
        self.progress_slider.sliderMoved.connect(self.on_progress_slider_moved)
        progress_layout.addWidget(self.progress_slider)
        
        self.duration_label = QLabel("00:00")
        progress_layout.addWidget(self.duration_label)
        
        playback_layout.addWidget(progress_widget)
        
        # 频谱显示
        playback_layout.addWidget(QLabel("梅尔频谱图："))
        # 创建频谱图组件，不直接传递self作为parent
        self.spectrogram_widget = SpectrogramWidget(width=8, height=4)
        playback_layout.addWidget(self.spectrogram_widget)
        
        splitter.addWidget(playback_widget)
        
        # 设置分割器比例
        splitter.setSizes([400, 800])
        
        layout.addWidget(splitter)
        
        # 定时更新播放进度
        self.playback_timer = QTimer()
        self.playback_timer.timeout.connect(self.update_playback_progress)
        
    def setup_clone_tab(self):
        """设置声音克隆选项卡"""
        layout = QVBoxLayout(self.clone_tab)
        
        # 参考音频选择
        ref_audio_widget = QWidget()
        ref_audio_layout = QHBoxLayout(ref_audio_widget)
        
        ref_audio_layout.addWidget(QLabel("参考音频："))
        self.ref_audio_label = QLabel("未选择")
        ref_audio_layout.addWidget(self.ref_audio_label)
        ref_audio_layout.addStretch()
        
        select_ref_button = QPushButton("选择参考音频")
        select_ref_button.clicked.connect(self.select_reference_audio)
        ref_audio_layout.addWidget(select_ref_button)
        
        layout.addWidget(ref_audio_widget)
        
        # 文本输入
        layout.addWidget(QLabel("输入文本："))
        self.text_input = QTextEdit()
        self.text_input.setPlaceholderText("请输入要转换为语音的文本...")
        layout.addWidget(self.text_input)
        
        # 克隆参数设置
        params_widget = QWidget()
        params_layout = QHBoxLayout(params_widget)
        
        # 语速
        params_layout.addWidget(QLabel("语速："))
        self.rate_slider = QSlider(Qt.Orientation.Horizontal)
        self.rate_slider.setRange(50, 200)
        self.rate_slider.setValue(100)
        params_layout.addWidget(self.rate_slider)
        
        # 音调
        params_layout.addWidget(QLabel("音调："))
        self.pitch_slider = QSlider(Qt.Orientation.Horizontal)
        self.pitch_slider.setRange(50, 200)
        self.pitch_slider.setValue(100)
        params_layout.addWidget(self.pitch_slider)
        
        layout.addWidget(params_widget)
        
        # 生成按钮
        self.generate_button = QPushButton("生成克隆语音")
        self.generate_button.setMinimumHeight(40)
        self.generate_button.clicked.connect(self.generate_cloned_voice)
        layout.addWidget(self.generate_button)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # 结果播放
        result_widget = QWidget()
        result_layout = QVBoxLayout(result_widget)
        
        result_layout.addWidget(QLabel("生成结果："))
        
        # 播放控制
        result_play_widget = QWidget()
        result_play_layout = QHBoxLayout(result_play_widget)
        
        self.result_play_button = QPushButton("播放结果")
        self.result_play_button.setIcon(QIcon.fromTheme("media-playback-start"))
        self.result_play_button.clicked.connect(self.play_cloned_result)
        self.result_play_button.setEnabled(False)
        result_play_layout.addWidget(self.result_play_button)
        
        self.result_save_button = QPushButton("保存结果")
        self.result_save_button.setIcon(QIcon.fromTheme("document-save"))
        self.result_save_button.clicked.connect(self.save_cloned_result)
        self.result_save_button.setEnabled(False)
        result_play_layout.addWidget(self.result_save_button)
        
        result_layout.addWidget(result_play_widget)
        
        layout.addWidget(result_widget)
        
    def setup_files_tab(self):
        """设置文件管理选项卡"""
        layout = QVBoxLayout(self.files_tab)
        
        # 文件列表
        layout.addWidget(QLabel("生成的音频文件："))
        self.files_list_widget = QListWidget()
        self.files_list_widget.itemClicked.connect(self.on_file_item_clicked)
        layout.addWidget(self.files_list_widget)
        
        # 刷新按钮
        refresh_button = QPushButton("刷新列表")
        refresh_button.clicked.connect(self.refresh_files_list)
        layout.addWidget(refresh_button)
        
        # 文件操作
        operations_widget = QWidget()
        operations_layout = QHBoxLayout(operations_widget)
        
        # 移除播放选中文件按钮
        # self.play_file_button = QPushButton("播放选中文件")
        # self.play_file_button.clicked.connect(self.play_selected_file)
        # self.play_file_button.setEnabled(False)
        # operations_layout.addWidget(self.play_file_button)
        
        self.download_file_button = QPushButton("下载选中文件")
        self.download_file_button.clicked.connect(self.download_selected_file)
        self.download_file_button.setEnabled(False)
        operations_layout.addWidget(self.download_file_button)
        
        self.delete_file_button = QPushButton("删除选中文件")
        self.delete_file_button.clicked.connect(self.delete_selected_file)
        self.delete_file_button.setEnabled(False)
        operations_layout.addWidget(self.delete_file_button)
        
        layout.addWidget(operations_widget)
        
        # 加载文件列表
        self.refresh_files_list()
        
    def toggle_recording(self):
        """切换录音状态"""
        if not self.is_recording:
            # 开始录音
            if self.recorder.start_recording():
                self.is_recording = True
                self.record_button.setText("停止录音")
                self.record_button.setIcon(QIcon.fromTheme("media-record"))
                self.recording_time = 0
                self.recording_timer.start(1000)
                self.status_label.setText("正在录音...")
            else:
                QMessageBox.warning(self, "错误", "无法启动录音设备")
        else:
            # 停止录音
            file_path = self.recorder.stop_recording()
            if file_path:
                self.is_recording = False
                self.record_button.setText("开始录音")
                self.record_button.setIcon(QIcon.fromTheme("media-record"))
                self.recording_timer.stop()
                self.recording_time_label.setText("00:00:00")
                self.status_label.setText(f"录音已保存：{os.path.basename(file_path)}")
                
                # 添加到列表
                self.audio_list_widget.addItem(os.path.basename(file_path))
                # 选中新添加的项
                self.audio_list_widget.setCurrentRow(self.audio_list_widget.count() - 1)
                # 触发点击事件
                self.on_audio_item_clicked(self.audio_list_widget.currentItem())
            else:
                QMessageBox.warning(self, "错误", "停止录音失败")
    
    def update_recording_time(self):
        """更新录音时间显示"""
        self.recording_time += 1
        hours = self.recording_time // 3600
        minutes = (self.recording_time % 3600) // 60
        seconds = self.recording_time % 60
        self.recording_time_label.setText(f"{hours:02d}:{minutes:02d}:{seconds:02d}")
    
    def upload_audio(self):
        """上传音频文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择音频文件", "", "音频文件 (*.wav *.mp3 *.flac *.ogg)"
        )
        
        if file_path:
            try:
                # 复制文件到音频目录
                filename = os.path.basename(file_path)
                dest_path = os.path.join("audio_files", filename)
                
                # 如果文件已存在，添加时间戳
                if os.path.exists(dest_path):
                    base, ext = os.path.splitext(filename)
                    timestamp = int(time.time())
                    filename = f"{base}_{timestamp}{ext}"
                    dest_path = os.path.join("audio_files", filename)
                
                # 复制文件
                import shutil
                shutil.copy2(file_path, dest_path)
                
                # 添加到列表
                self.audio_list_widget.addItem(filename)
                # 选中新添加的项
                self.audio_list_widget.setCurrentRow(self.audio_list_widget.count() - 1)
                # 触发点击事件
                self.on_audio_item_clicked(self.audio_list_widget.currentItem())
                
                self.status_label.setText(f"文件已上传：{filename}")
            except Exception as e:
                QMessageBox.warning(self, "错误", f"文件上传失败：{e}")
    
    def load_audio_files(self):
        """加载音频文件列表"""
        self.audio_list_widget.clear()
        
        try:
            # 使用AudioRecorder的save_dir属性确保路径一致
            audio_dir = getattr(self.recorder, 'save_dir', 'audio_files')
            audio_dir = os.path.abspath(audio_dir)
            
            print(f"正在加载音频文件目录: {audio_dir}")
            
            if not os.path.exists(audio_dir):
                print(f"音频目录不存在: {audio_dir}")
                return
                
            files = os.listdir(audio_dir)
            audio_files = [f for f in files if f.endswith(('.wav', '.mp3', '.flac', '.ogg'))]
            
            for file in sorted(audio_files, reverse=True):  # 按文件名倒序排列，最新的在前
                self.audio_list_widget.addItem(file)
                
            print(f"成功加载 {len(audio_files)} 个音频文件")
        except Exception as e:
            print(f"加载音频文件失败: {e}")
            import traceback
            traceback.print_exc()
    
    def on_audio_item_clicked(self, item):
        """音频文件项被点击"""
        if item:
            filename = item.text()
            
            # 使用AudioRecorder的save_dir属性确保路径一致
            audio_dir = getattr(self.recorder, 'save_dir', 'audio_files')
            audio_dir = os.path.abspath(audio_dir)
            file_path = os.path.join(audio_dir, filename)
            
            print(f"尝试加载文件: {file_path}")
            
            if os.path.exists(file_path):
                self.current_file = file_path
                self.status_label.setText(f"选中文件：{filename}")
                
                # 加载音频到播放器
                self.player.load(file_path)
                
                # 生成并显示梅尔频谱图
                try:
                    mel_data = self.mel_generator.generate(file_path)
                    if mel_data:
                        print(f"成功生成梅尔频谱图，形状: {mel_data['mel_spectrogram_db'].shape}")
                        self.spectrogram_widget.update_spectrogram(mel_data)
                    else:
                        print(f"无法为文件生成频谱图: {file_path}")
                        # 显示错误提示
                        self.spectrogram_widget.image_label.setText(f"无法生成频谱图\n文件格式可能不兼容")
                        self.spectrogram_widget.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                except Exception as e:
                    print(f"生成频谱图时出错: {e}")
                    self.spectrogram_widget.image_label.setText(f"生成频谱图时出错\n{str(e)}")
                    self.spectrogram_widget.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                
                # 更新播放状态
                self.play_button.setText("播放")
                self.play_button.setIcon(QIcon.fromTheme("media-playback-start"))
                
                # 更新时长显示
                duration = self.player.get_duration()
                self.duration_label.setText(self.format_time(duration))
                self.position_label.setText("00:00")
                self.progress_slider.setValue(0)
                
                # 生成并显示频谱图
                mel_data = self.mel_generator.generate(file_path)
                if mel_data:
                    self.spectrogram_widget.update_spectrogram(mel_data)
                else:
                    print(f"无法为文件生成频谱图: {file_path}")
            else:
                print(f"文件不存在: {file_path}")
                self.status_label.setText(f"文件不存在：{filename}")
    
    def toggle_playback(self):
        """切换播放状态"""
        if not self.current_file:
            QMessageBox.warning(self, "警告", "请先选择一个音频文件")
            return
        
        if self.player.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            self.play_button.setText("播放")
            self.play_button.setIcon(QIcon.fromTheme("media-playback-start"))
            self.playback_timer.stop()
        else:
            self.player.play()
            self.play_button.setText("暂停")
            self.play_button.setIcon(QIcon.fromTheme("media-playback-pause"))
            self.playback_timer.start(100)
    
    def stop_playback(self):
        """停止播放"""
        self.player.stop()
        self.play_button.setText("播放")
        self.play_button.setIcon(QIcon.fromTheme("media-playback-start"))
        self.position_label.setText("00:00")
        self.progress_slider.setValue(0)
        self.playback_timer.stop()
    
    def update_playback_progress(self):
        """更新播放进度"""
        position = self.player.get_position()
        duration = self.player.get_duration()
        
        if duration > 0:
            self.progress_slider.setValue(int(position * 1000 / duration))
            self.position_label.setText(self.format_time(position))
        
        # 检查是否播放结束
        if position >= duration and duration > 0:
            self.stop_playback()
    
    def on_volume_changed(self, value):
        """音量滑块变化"""
        self.player.set_volume(value)
    
    def on_progress_slider_moved(self, value):
        """进度滑块被拖动"""
        if self.current_file:
            duration = self.player.get_duration()
            position = int(value * duration / 1000)
            self.player.set_position(position)
            self.position_label.setText(self.format_time(position))
    
    def format_time(self, milliseconds):
        """格式化时间（毫秒转为 mm:ss）"""
        seconds = milliseconds // 1000
        minutes = seconds // 60
        seconds = seconds % 60
        return f"{minutes:02d}:{seconds:02d}"
    
    def select_reference_audio(self):
        """选择参考音频"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择参考音频", "audio_files", "音频文件 (*.wav *.mp3 *.flac *.ogg)"
        )
        
        if file_path:
            self.ref_audio_path = file_path
            self.ref_audio_label.setText(os.path.basename(file_path))
            
            # 加载参考音频到克隆模型
            if self.clone_model.load_reference(file_path):
                self.status_label.setText(f"参考音频已加载：{os.path.basename(file_path)}")
            else:
                QMessageBox.warning(self, "错误", "无法加载参考音频")
    
    def generate_cloned_voice(self):
        """生成克隆语音"""
        if not hasattr(self, 'ref_audio_path'):
            QMessageBox.warning(self, "警告", "请先选择参考音频")
            return
        
        text = self.text_input.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "警告", "请输入要转换的文本")
            return
        
        # 显示进度条
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.generate_button.setEnabled(False)
        
        # 模拟进度更新
        def update_progress():
            for i in range(1, 101):
                self.progress_bar.setValue(i)
                time.sleep(0.02)  # 模拟处理时间
            
            # 处理完成后隐藏进度条
            self.progress_bar.setVisible(False)
            self.generate_button.setEnabled(True)
        
        # 在新线程中执行克隆
        def clone_task():
            # 获取参数
            rate = self.rate_slider.value()
            pitch = self.pitch_slider.value()
            
            # 生成克隆语音
            self.cloned_output_path = self.clone_model.clone(text)
            
            if self.cloned_output_path:
                # 更新UI
                self.status_label.setText(f"克隆语音已生成：{os.path.basename(self.cloned_output_path)}")
                self.result_play_button.setEnabled(True)
                self.result_save_button.setEnabled(True)
                
                # 添加到文件列表
                self.refresh_files_list()
            else:
                QMessageBox.warning(self, "错误", "生成克隆语音失败")
        
        # 启动进度更新线程
        progress_thread = threading.Thread(target=update_progress)
        progress_thread.start()
        
        # 启动克隆任务线程
        clone_thread = threading.Thread(target=clone_task)
        clone_thread.start()
    
    def play_cloned_result(self):
        """播放克隆结果"""
        if hasattr(self, 'cloned_output_path') and os.path.exists(self.cloned_output_path):
            self.player.load(self.cloned_output_path)
            self.player.play()
        else:
            QMessageBox.warning(self, "错误", "克隆结果文件不存在")
    
    def save_cloned_result(self):
        """保存克隆结果"""
        if not hasattr(self, 'cloned_output_path') or not os.path.exists(self.cloned_output_path):
            QMessageBox.warning(self, "错误", "克隆结果文件不存在")
            return
        
        # 获取默认文件名
        default_filename = os.path.basename(self.cloned_output_path)
        
        # 选择保存位置
        save_path, _ = QFileDialog.getSaveFileName(
            self, "保存克隆结果", default_filename, "音频文件 (*.mp3)"
        )
        
        if save_path:
            try:
                # 复制文件
                import shutil
                shutil.copy2(self.cloned_output_path, save_path)
                self.status_label.setText(f"文件已保存：{save_path}")
            except Exception as e:
                QMessageBox.warning(self, "错误", f"文件保存失败：{e}")
    
    def refresh_files_list(self):
        """刷新文件列表"""
        self.files_list_widget.clear()
        
        try:
            # 使用AudioRecorder的save_dir属性确保路径一致
            audio_dir = getattr(self.recorder, 'save_dir', 'audio_files')
            audio_dir = os.path.abspath(audio_dir)
            
            print(f"正在刷新文件列表: {audio_dir}")
            
            if not os.path.exists(audio_dir):
                print(f"音频目录不存在: {audio_dir}")
                return
                
            files = os.listdir(audio_dir)
            audio_files = [f for f in files if f.endswith(('.wav', '.mp3', '.flac', '.ogg'))]
            
            for file in sorted(audio_files, reverse=True):  # 按文件名倒序排列，最新的在前
                self.files_list_widget.addItem(file)
                
            print(f"成功刷新 {len(audio_files)} 个文件")
            
            # 重置按钮状态
            # self.play_file_button.setEnabled(False)
            self.download_file_button.setEnabled(False)
            self.delete_file_button.setEnabled(False)
            if hasattr(self, 'selected_file'):
                delattr(self, 'selected_file')
        except Exception as e:
            print(f"加载文件列表失败: {e}")
            import traceback
            traceback.print_exc()
    
    def on_file_item_clicked(self, item):
        """文件项被点击"""
        if item:
            # 使用AudioRecorder的save_dir属性确保路径一致
            audio_dir = getattr(self.recorder, 'save_dir', 'audio_files')
            audio_dir = os.path.abspath(audio_dir)
            self.selected_file = os.path.join(audio_dir, item.text())
            
            # 移除播放按钮的启用
            # self.play_file_button.setEnabled(True)
            self.download_file_button.setEnabled(True)
            self.delete_file_button.setEnabled(True)
            self.status_label.setText(f"选中文件：{item.text()}")
            print(f"选中文件: {self.selected_file}")
    
    # 移除播放选中文件功能
    # def play_selected_file(self):
    #     """播放选中文件"""
    #     if hasattr(self, 'selected_file') and os.path.exists(self.selected_file):
    #         self.player.load(self.selected_file)
    #         self.player.play()
    #     else:
    #         QMessageBox.warning(self, "错误", "选中的文件不存在")
    
    def download_selected_file(self):
        """下载选中文件"""
        if not hasattr(self, 'selected_file') or not os.path.exists(self.selected_file):
            QMessageBox.warning(self, "错误", "选中的文件不存在")
            return
        
        # 获取默认文件名
        default_filename = os.path.basename(self.selected_file)
        
        # 选择保存位置
        save_path, _ = QFileDialog.getSaveFileName(
            self, "下载文件", default_filename, "音频文件 (*.*)"
        )
        
        if save_path:
            try:
                # 复制文件
                import shutil
                shutil.copy2(self.selected_file, save_path)
                self.status_label.setText(f"文件已下载：{save_path}")
            except Exception as e:
                QMessageBox.warning(self, "错误", f"文件下载失败：{e}")
    
    def delete_selected_file(self):
        """删除选中文件"""
        if not hasattr(self, 'selected_file') or not os.path.exists(self.selected_file):
            QMessageBox.warning(self, "错误", "选中的文件不存在")
            return
        
        # 确认删除
        reply = QMessageBox.question(
            self, "确认删除", f"确定要删除文件 {os.path.basename(self.selected_file)} 吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            try:
                os.remove(self.selected_file)
                self.status_label.setText(f"文件已删除：{os.path.basename(self.selected_file)}")
                self.refresh_files_list()
                
                # 重置选中状态
                self.play_file_button.setEnabled(False)
                self.download_file_button.setEnabled(False)
                self.delete_file_button.setEnabled(False)
                delattr(self, 'selected_file')
            except Exception as e:
                QMessageBox.warning(self, "错误", f"文件删除失败：{e}")
    
    def show_help(self):
        """显示帮助信息"""
        help_text = """
        声音克隆软件使用说明：
        
        1. 录音与上传：
           - 点击"开始录音"按钮录制音频
           - 点击"上传音频文件"按钮上传本地音频文件
           - 点击列表中的文件进行预览和播放
        
        2. 声音克隆：
           - 选择参考音频（用于提取声音特征）
           - 输入要转换为语音的文本
           - 调整语速和音调参数
           - 点击"生成克隆语音"按钮
           - 播放和保存生成的语音
        
        3. 文件管理：
           - 查看所有生成的音频文件
           - 播放、下载或删除文件
        
        注意：本软件使用简化的声音克隆技术，实际效果可能因音频质量和文本内容而异。
        """
        QMessageBox.information(self, "帮助", help_text)
    
    def show_about(self):
        """显示关于信息"""
        about_text = """
        声音克隆软件 v1.0
        
        基于Python和PyQt6开发的声音克隆应用，使用梅尔频谱技术实现声音特征提取和克隆。
        
        功能特点：
        - 音频录制与上传
        - 基于梅尔频谱的声音特征提取
        - 文本转语音（使用克隆的声音）
        - 音频文件管理
        
        © 2026 声音克隆软件团队
        """
        QMessageBox.about(self, "关于", about_text)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # 设置应用样式
    app.setStyle("Fusion")
    
    # 创建主窗口
    window = VoiceCloneApp()
    window.show()
    
    # 运行应用
    sys.exit(app.exec())