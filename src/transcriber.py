"""
Speech transcription module using Whisper or similar ASR models.
"""
import numpy as np
import torch
from typing import Dict, Optional
import warnings
warnings.filterwarnings("ignore")


class SpeechTranscriber:
    """Transcribes speech segments to text."""
    
    def __init__(self, model_size: str = "base", device: Optional[str] = None):
        """
        Initialize speech transcriber.
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
            device: Device to run model on (cuda/cpu)
        """
        self.model_size = model_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        print(f"Transcriber will use device: {self.device}")
    
    def load_model(self):
        """Load Whisper model lazily."""
        if self.model is None:
            try:
                import whisper
                print(f"Loading Whisper {self.model_size} model...")
                self.model = whisper.load_model(self.model_size, device=self.device)
                print("Model loaded successfully")
            except ImportError:
                print("Whisper not available, using fallback transcription")
                self.model = "fallback"
            except Exception as e:
                print(f"Error loading Whisper: {e}")
                self.model = "fallback"
    
    def transcribe(
        self, audio: np.ndarray, sr: int, language: str = None
    ) -> Dict[str, any]:
        """
        Transcribe speech audio to text.
        
        Args:
            audio: Audio segment
            sr: Sample rate
            language: Language code (e.g., 'en' for English)
            
        Returns:
            Dictionary with transcription and metadata
        """
        self.load_model()
        
        if self.model == "fallback":
            return self._fallback_transcription(audio, sr)
        
        try:
            # Whisper expects float32 audio normalized to [-1, 1]
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            
            # Normalize
            max_val = np.abs(audio).max()
            if max_val > 0:
                audio = audio / max_val
            
            # Transcribe
            result = self.model.transcribe(
                audio,
                language=language,  # None = auto-detect
                task="transcribe",
                fp16=(self.device == "cuda")
            )
            
            return {
                "text": result["text"].strip(),
                "language": result.get("language", language),
                "segments": [
                    {
                        "start": seg["start"],
                        "end": seg["end"],
                        "text": seg["text"].strip()
                    }
                    for seg in result.get("segments", [])
                ]
            }
        
        except Exception as e:
            print(f"Transcription error: {e}")
            return self._fallback_transcription(audio, sr)
    
    def _fallback_transcription(self, audio: np.ndarray, sr: int) -> Dict:
        """
        Fallback transcription when Whisper is not available.
        
        Args:
            audio: Audio data
            sr: Sample rate
            
        Returns:
            Mock transcription result
        """
        duration = len(audio) / sr
        return {
            "text": f"[Speech detected - {duration:.1f}s duration]",
            "language": "en",
            "segments": [
                {
                    "start": 0.0,
                    "end": duration,
                    "text": f"[Speech segment - {duration:.1f}s]"
                }
            ],
            "note": "Whisper model not available - using fallback"
        }
    
    def get_word_timestamps(self, result: Dict) -> list:
        """
        Extract word-level timestamps if available.
        
        Args:
            result: Transcription result
            
        Returns:
            List of words with timestamps
        """
        words = []
        for segment in result.get("segments", []):
            if "words" in segment:
                words.extend(segment["words"])
        return words
