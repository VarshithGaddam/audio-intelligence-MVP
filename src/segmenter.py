"""
Audio segmentation module for separating music and speech.
"""
import numpy as np
import librosa
from typing import List, Dict, Tuple


class AudioSegmenter:
    """Segments audio into music and speech regions."""
    
    def __init__(self, frame_length: int = 2048, hop_length: int = 512):
        """
        Initialize segmenter.
        
        Args:
            frame_length: Frame length for analysis
            hop_length: Hop length for analysis
        """
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.min_segment_duration = 0.5  # 500ms minimum
        self.merge_gap_threshold = 0.5   # Merge segments if gap is less than this
        self.smoothing_window = 5        # Frames to smooth predictions (prevents flip-flopping)
    
    def segment_audio(self, audio: np.ndarray, sr: int) -> List[Dict]:
        """
        Segment audio into music and speech regions using acoustic features.
        
        Args:
            audio: Audio data
            sr: Sample rate
            
        Returns:
            List of segments with type, start_time, end_time
        """
        # Extract features for classification
        spectral_centroids = librosa.feature.spectral_centroid(
            y=audio, sr=sr, n_fft=self.frame_length, hop_length=self.hop_length
        )[0]
        
        spectral_rolloff = librosa.feature.spectral_rolloff(
            y=audio, sr=sr, n_fft=self.frame_length, hop_length=self.hop_length
        )[0]
        
        zero_crossing_rate = librosa.feature.zero_crossing_rate(
            y=audio, frame_length=self.frame_length, hop_length=self.hop_length
        )[0]
        
        # Additional feature: RMS energy (helps detect speech)
        rms_energy = librosa.feature.rms(
            y=audio, frame_length=self.frame_length, hop_length=self.hop_length
        )[0]
        
        # Normalize safely to avoid division by zero
        spectral_centroids = spectral_centroids / (np.max(spectral_centroids) + 1e-6)
        spectral_rolloff = spectral_rolloff / (np.max(spectral_rolloff) + 1e-6)
        zero_crossing_rate = zero_crossing_rate / (np.max(zero_crossing_rate) + 1e-6)
        rms_energy = rms_energy / (np.max(rms_energy) + 1e-6)
        
        # Music likelihood score
        # Speech typically has:
        # - Higher zero crossing rate (more variation)
        # - Lower spectral centroid (focused frequencies)
        # - Variable energy (pauses and emphasis)
        music_score = (
            0.3 * spectral_centroids +
            0.3 * spectral_rolloff +
            0.2 * (1 - zero_crossing_rate) +
            0.2 * rms_energy  # Music tends to have more consistent energy
        )
        
        # Threshold-based segmentation (lower = more speech detected)
        threshold = 0.45  # Tuned for better speech detection
        is_music = music_score > threshold
        
        # 🔥 SMOOTH predictions to prevent flip-flopping (key improvement!)
        is_music = self._smooth_predictions(is_music, window=self.smoothing_window)
        
        # Convert frame-level predictions to time segments
        segments = self._frames_to_segments(is_music, sr)
        
        # Merge adjacent segments of the same type
        segments = self._merge_adjacent_segments(segments)
        
        # Filter out very short segments
        segments = self._filter_short_segments(segments)
        
        return segments
    
    def _smooth_predictions(self, predictions: np.ndarray, window: int = 5) -> np.ndarray:
        """
        Smooth predictions to remove rapid speech/music flips.
        Uses a sliding window to reduce frame-level noise.
        
        Args:
            predictions: Boolean array of music/speech predictions
            window: Window size for smoothing (default: 5 frames)
            
        Returns:
            Smoothed predictions
        """
        smoothed = predictions.copy()
        half_window = window // 2
        
        for i in range(len(predictions)):
            start = max(0, i - half_window)
            end = min(len(predictions), i + half_window + 1)
            # Use majority voting within window
            smoothed[i] = np.mean(predictions[start:end]) > 0.5
        
        return smoothed
    
    def _frames_to_segments(self, predictions: np.ndarray, sr: int) -> List[Dict]:
        """
        Convert frame-level predictions to time segments.
        
        Args:
            predictions: Boolean array of music/speech predictions
            sr: Sample rate
            
        Returns:
            List of segment dictionaries
        """
        segments = []
        current_type = "music" if predictions[0] else "speech"
        start_frame = 0
        
        for i in range(1, len(predictions)):
            new_type = "music" if predictions[i] else "speech"
            
            if new_type != current_type:
                # End current segment
                start_time = (start_frame * self.hop_length) / sr
                end_time = (i * self.hop_length) / sr
                
                segments.append({
                    "type": current_type,
                    "start_time": start_time,
                    "end_time": end_time,
                    "duration": end_time - start_time
                })
                
                current_type = new_type
                start_frame = i
        
        # Add final segment
        start_time = (start_frame * self.hop_length) / sr
        end_time = (len(predictions) * self.hop_length) / sr
        segments.append({
            "type": current_type,
            "start_time": start_time,
            "end_time": end_time,
            "duration": end_time - start_time
        })
        
        return segments
    
    def _merge_adjacent_segments(self, segments: List[Dict]) -> List[Dict]:
        """
        Merge adjacent segments of the same type if gap is small.
        
        Args:
            segments: List of segments
            
        Returns:
            Merged segments
        """
        if not segments:
            return segments
        
        merged = [segments[0].copy()]
        
        for current in segments[1:]:
            previous = merged[-1]
            
            # Check if same type and gap is small
            gap = current['start_time'] - previous['end_time']
            
            if (current['type'] == previous['type'] and 
                gap <= self.merge_gap_threshold):
                # Merge with previous segment
                previous['end_time'] = current['end_time']
                previous['duration'] = previous['end_time'] - previous['start_time']
            else:
                # Add as new segment
                merged.append(current.copy())
        
        return merged
    
    def _filter_short_segments(self, segments: List[Dict]) -> List[Dict]:
        """
        Filter out very short segments.
        
        Args:
            segments: List of segments
            
        Returns:
            Filtered segments (keeps segments >= min_segment_duration)
        """
        filtered = [seg for seg in segments 
                   if seg['duration'] >= self.min_segment_duration]
        
        # Return original if all filtered (safety check)
        return filtered if filtered else segments
    
    def extract_segment_audio(
        self, audio: np.ndarray, sr: int, start_time: float, end_time: float
    ) -> np.ndarray:
        """
        Extract audio for a specific time segment.
        
        Args:
            audio: Full audio data
            sr: Sample rate
            start_time: Start time in seconds
            end_time: End time in seconds
            
        Returns:
            Audio segment
        """
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        return audio[start_sample:end_sample]
