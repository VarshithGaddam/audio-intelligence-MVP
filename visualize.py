"""
Standalone visualization script for audio analysis results.
"""
import argparse
import json
import os
import numpy as np
import librosa
from src.visualizer import AudioVisualizer


def main():
    parser = argparse.ArgumentParser(
        description="Create visualizations from audio analysis results"
    )
    parser.add_argument(
        "--audio",
        type=str,
        required=True,
        help="Path to audio file"
    )
    parser.add_argument(
        "--results",
        type=str,
        required=True,
        help="Path to results JSON file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="visualizations",
        help="Output directory for visualizations (default: visualizations)"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load audio
    print(f"Loading audio: {args.audio}")
    audio, sr = librosa.load(args.audio, sr=16000, mono=True)
    
    # Load results
    print(f"Loading results: {args.results}")
    with open(args.results, 'r') as f:
        results = json.load(f)
    
    # Create visualizer
    visualizer = AudioVisualizer()
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    segments = results['segments']
    summary = results['summary']
    duration = results['audio_info']['duration_seconds']
    
    # Timeline
    print("  Creating timeline...")
    timeline_img = visualizer.create_timeline_visualization(segments, duration)
    save_base64_image(timeline_img, os.path.join(args.output_dir, 'timeline.png'))
    
    # Distribution
    print("  Creating distribution chart...")
    dist_img = visualizer.create_segment_distribution(summary)
    save_base64_image(dist_img, os.path.join(args.output_dir, 'distribution.png'))
    
    # Waveform
    print("  Creating waveform...")
    wave_img = visualizer.create_waveform_with_segments(audio, sr, segments)
    save_base64_image(wave_img, os.path.join(args.output_dir, 'waveform.png'))
    
    # Spectrogram
    print("  Creating spectrogram...")
    spec_img = visualizer.create_spectrogram_with_segments(audio, sr, segments)
    save_base64_image(spec_img, os.path.join(args.output_dir, 'spectrogram.png'))
    
    # Instruments
    print("  Creating instrument chart...")
    inst_img = visualizer.create_instrument_confidence_chart(segments)
    save_base64_image(inst_img, os.path.join(args.output_dir, 'instruments.png'))
    
    print(f"\n✓ Visualizations saved to: {args.output_dir}/")
    print("  - timeline.png")
    print("  - distribution.png")
    print("  - waveform.png")
    print("  - spectrogram.png")
    print("  - instruments.png")


def save_base64_image(base64_str: str, output_path: str):
    """Save base64 encoded image to file."""
    import base64
    
    # Remove data URL prefix
    if base64_str.startswith('data:image'):
        base64_str = base64_str.split(',')[1]
    
    # Decode and save
    img_data = base64.b64decode(base64_str)
    with open(output_path, 'wb') as f:
        f.write(img_data)


if __name__ == "__main__":
    main()
