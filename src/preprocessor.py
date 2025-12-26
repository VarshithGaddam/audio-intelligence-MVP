"""
Audio preprocessing module for loading and normalizing audio files.
"""
import librosa
import numpy as np
import soundfile as sf
from typing import Tuple, Optional


class AudioPreprocessor:
    """Handles audio loading, resampling, and normalization."""
    
    def __init__(self, target_sr: int = 16000):
        """
        Initialize preprocessor.
        
        Args:
            target_sr: Target sample rate for processing
        """
        self.target_sr = target_sr
    
    def load_audio(self, audio_path: str, mono: bool = True) -> Tuple[np.ndarray, int]:
        """
        Load audio file and convert to target sample rate.
        
        Args:
            audio_path: Path to audio file
            mono: Convert to mono if True
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        try:
            audio, sr = librosa.load(audio_path, sr=self.target_sr, mono=mono)
            print(f"Loaded audio: {audio_path}")
            print(f"Duration: {len(audio) / sr:.2f} seconds")
            print(f"Sample rate: {sr} Hz")
            return audio, sr
        except Exception as e:
            raise ValueError(f"Error loading audio file: {e}")
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio to [-1, 1] range.
        
        Args:
            audio: Audio data
            
        Returns:
            Normalized audio
        """
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val
        return audio
    
    def split_stereo(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Split stereo audio into left and right channels.
        
        Args:
            audio: Stereo audio data (2, n_samples)
            
        Returns:
            Tuple of (left_channel, right_channel)
        """
        if audio.ndim == 2:
            return audio[0], audio[1]
        else:
            return audio, audio
    
    def get_audio_info(self, audio: np.ndarray, sr: int) -> dict:
        """
        Get basic audio information.
        
        Args:
            audio: Audio data
            sr: Sample rate
            
        Returns:
            Dictionary with audio info
        """
        return {
            "duration_seconds": len(audio) / sr,
            "sample_rate": sr,
            "num_samples": len(audio),
            "channels": 1 if audio.ndim == 1 else audio.shape[0]
        }
