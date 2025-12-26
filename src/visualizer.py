"""
Visualization module for audio analysis results.
"""
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for web
import matplotlib.pyplot as plt
import numpy as np
import librosa
import librosa.display
from typing import Dict, List
import io
import base64


class AudioVisualizer:
    """Creates visualizations for audio analysis results."""
    
    def __init__(self, figsize=(12, 8)):
        """
        Initialize visualizer.
        
        Args:
            figsize: Figure size for plots
        """
        self.figsize = figsize
        plt.style.use('seaborn-v0_8-darkgrid')
    
    def create_timeline_visualization(
        self, segments: List[Dict], duration: float
    ) -> str:
        """
        Create a timeline visualization of segments.
        
        Args:
            segments: List of segment dictionaries
            duration: Total audio duration
            
        Returns:
            Base64 encoded PNG image
        """
        fig, ax = plt.subplots(figsize=(12, 3))
        
        # Color mapping
        colors = {
            'music': '#764ba2',
            'speech': '#667eea',
            'mixed': '#f093fb'
        }
        
        # Plot segments
        for segment in segments:
            start = segment['start_time']
            end = segment['end_time']
            seg_type = segment['type']
            
            ax.barh(
                0, 
                end - start, 
                left=start, 
                height=0.5,
                color=colors.get(seg_type, '#cccccc'),
                edgecolor='white',
                linewidth=2,
                label=seg_type if seg_type not in [s.get_label() for s in ax.patches] else ""
            )
            
            # Add segment ID
            mid = (start + end) / 2
            if end - start > 1:  # Only show ID if segment is wide enough
                ax.text(
                    mid, 0, str(segment['segment_id']),
                    ha='center', va='center',
                    color='white', fontweight='bold', fontsize=10
                )
        
        ax.set_xlim(0, duration)
        ax.set_ylim(-0.5, 0.5)
        ax.set_xlabel('Time (seconds)', fontsize=12)
        ax.set_yticks([])
        ax.set_title('Audio Segmentation Timeline', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return self._fig_to_base64(fig)
    
    def create_segment_distribution(self, summary: Dict) -> str:
        """
        Create a pie chart of segment distribution.
        
        Args:
            summary: Summary dictionary with segment counts
            
        Returns:
            Base64 encoded PNG image
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        labels = []
        sizes = []
        colors = []
        
        if summary.get('music_segments', 0) > 0:
            labels.append(f"Music ({summary['music_segments']})")
            sizes.append(summary['total_music_duration'])
            colors.append('#764ba2')
        
        if summary.get('speech_segments', 0) > 0:
            labels.append(f"Speech ({summary['speech_segments']})")
            sizes.append(summary['total_speech_duration'])
            colors.append('#667eea')
        
        if summary.get('mixed_segments', 0) > 0:
            labels.append(f"Mixed ({summary['mixed_segments']})")
            sizes.append(summary['total_mixed_duration'])
            colors.append('#f093fb')
        
        if sizes:
            wedges, texts, autotexts = ax.pie(
                sizes,
                labels=labels,
                colors=colors,
                autopct='%1.1f%%',
                startangle=90,
                textprops={'fontsize': 11}
            )
            
            # Make percentage text bold and white
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
        
        ax.set_title('Content Distribution by Duration', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return self._fig_to_base64(fig)
    
    def create_waveform_with_segments(
        self, audio: np.ndarray, sr: int, segments: List[Dict]
    ) -> str:
        """
        Create waveform visualization with segment overlays.
        
        Args:
            audio: Audio data
            sr: Sample rate
            segments: List of segments
            
        Returns:
            Base64 encoded PNG image
        """
        fig, ax = plt.subplots(figsize=(12, 4))
        
        # Plot waveform
        times = np.arange(len(audio)) / sr
        ax.plot(times, audio, color='#333333', linewidth=0.5, alpha=0.7)
        ax.fill_between(times, audio, alpha=0.3, color='#667eea')
        
        # Color mapping
        colors = {
            'music': '#764ba2',
            'speech': '#667eea',
            'mixed': '#f093fb'
        }
        
        # Overlay segments
        for segment in segments:
            start = segment['start_time']
            end = segment['end_time']
            seg_type = segment['type']
            
            ax.axvspan(
                start, end,
                alpha=0.2,
                color=colors.get(seg_type, '#cccccc'),
                label=seg_type if seg_type not in [l.get_label() for l in ax.collections] else ""
            )
        
        ax.set_xlabel('Time (seconds)', fontsize=12)
        ax.set_ylabel('Amplitude', fontsize=12)
        ax.set_title('Waveform with Segment Overlay', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return self._fig_to_base64(fig)
    
    def create_spectrogram_with_segments(
        self, audio: np.ndarray, sr: int, segments: List[Dict]
    ) -> str:
        """
        Create spectrogram visualization with segment markers.
        
        Args:
            audio: Audio data
            sr: Sample rate
            segments: List of segments
            
        Returns:
            Base64 encoded PNG image
        """
        fig, ax = plt.subplots(figsize=(12, 5))
        
        # Compute spectrogram
        D = librosa.amplitude_to_db(
            np.abs(librosa.stft(audio)), ref=np.max
        )
        
        # Plot spectrogram
        img = librosa.display.specshow(
            D, sr=sr, x_axis='time', y_axis='hz',
            ax=ax, cmap='viridis'
        )
        
        # Add segment boundaries
        for segment in segments:
            start = segment['start_time']
            end = segment['end_time']
            
            # Vertical lines at boundaries
            ax.axvline(start, color='white', linestyle='--', linewidth=1, alpha=0.7)
            ax.axvline(end, color='white', linestyle='--', linewidth=1, alpha=0.7)
            
            # Label at top
            mid = (start + end) / 2
            seg_type = segment['type']
            label = f"{seg_type[0].upper()}{segment['segment_id']}"
            ax.text(
                mid, ax.get_ylim()[1] * 0.9, label,
                ha='center', va='top',
                color='white', fontsize=8,
                bbox=dict(boxstyle='round', facecolor='black', alpha=0.5)
            )
        
        fig.colorbar(img, ax=ax, format='%+2.0f dB')
        ax.set_title('Spectrogram with Segment Boundaries', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        return self._fig_to_base64(fig)
    
    def create_instrument_confidence_chart(self, segments: List[Dict]) -> str:
        """
        Create bar chart of instrument confidence scores.
        
        Args:
            segments: List of segments with instrument data
            
        Returns:
            Base64 encoded PNG image
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Collect all instruments and their max confidence
        instrument_scores = {}
        for segment in segments:
            if 'instruments' in segment:
                for inst in segment['instruments']:
                    name = inst['instrument']
                    conf = inst['confidence']
                    if name not in instrument_scores or conf > instrument_scores[name]:
                        instrument_scores[name] = conf
        
        if instrument_scores:
            instruments = list(instrument_scores.keys())
            confidences = [instrument_scores[i] * 100 for i in instruments]
            
            bars = ax.barh(instruments, confidences, color='#764ba2', alpha=0.8)
            
            # Add value labels
            for i, (bar, conf) in enumerate(zip(bars, confidences)):
                ax.text(
                    conf + 1, i, f'{conf:.1f}%',
                    va='center', fontsize=10, fontweight='bold'
                )
            
            ax.set_xlabel('Confidence (%)', fontsize=12)
            ax.set_title('Detected Instruments (Max Confidence)', fontsize=14, fontweight='bold')
            ax.set_xlim(0, 100)
            ax.grid(True, alpha=0.3, axis='x')
        else:
            ax.text(0.5, 0.5, 'No instruments detected', 
                   ha='center', va='center', fontsize=14)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
        
        plt.tight_layout()
        return self._fig_to_base64(fig)
    
    def create_comprehensive_dashboard(
        self, audio: np.ndarray, sr: int, results: Dict
    ) -> Dict[str, str]:
        """
        Create all visualizations for a comprehensive dashboard.
        
        Args:
            audio: Audio data
            sr: Sample rate
            results: Complete analysis results
            
        Returns:
            Dictionary of visualization names to base64 images
        """
        visualizations = {}
        
        segments = results['segments']
        summary = results['summary']
        duration = results['audio_info']['duration_seconds']
        
        # Create all visualizations
        visualizations['timeline'] = self.create_timeline_visualization(segments, duration)
        visualizations['distribution'] = self.create_segment_distribution(summary)
        visualizations['waveform'] = self.create_waveform_with_segments(audio, sr, segments)
        visualizations['spectrogram'] = self.create_spectrogram_with_segments(audio, sr, segments)
        visualizations['instruments'] = self.create_instrument_confidence_chart(segments)
        
        return visualizations
    
    def _fig_to_base64(self, fig) -> str:
        """
        Convert matplotlib figure to base64 encoded PNG.
        
        Args:
            fig: Matplotlib figure
            
        Returns:
            Base64 encoded string
        """
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        return f"data:image/png;base64,{img_base64}"
