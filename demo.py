"""
Demo script to test the Audio Intelligence MVP with sample audio.
"""
import numpy as np
import soundfile as sf
import os
from src.pipeline import AudioIntelligencePipeline


def generate_sample_audio():
    """Generate sample audio files for testing."""
    print("Generating sample audio files...")
    
    os.makedirs("sample_audio", exist_ok=True)
    
    sr = 16000
    duration = 5  # seconds
    
    # Generate speech-like audio (varying frequency)
    t = np.linspace(0, duration, sr * duration)
    speech_audio = np.sin(2 * np.pi * 200 * t) * np.exp(-t / 2)
    speech_audio += np.random.normal(0, 0.1, len(speech_audio))
    sf.write("sample_audio/speech_sample.wav", speech_audio, sr)
    print("  ✓ Created speech_sample.wav")
    
    # Generate music-like audio (chord progression)
    music_audio = (
        np.sin(2 * np.pi * 440 * t) +  # A4
        np.sin(2 * np.pi * 554 * t) +  # C#5
        np.sin(2 * np.pi * 659 * t)    # E5
    ) / 3
    sf.write("sample_audio/music_sample.wav", music_audio, sr)
    print("  ✓ Created music_sample.wav")
    
    # Generate mixed audio
    mixed_audio = np.concatenate([music_audio[:sr*2], speech_audio[sr*2:sr*4], music_audio[sr*4:]])
    sf.write("sample_audio/mixed_sample.wav", mixed_audio, sr)
    print("  ✓ Created mixed_sample.wav")
    
    print("\nSample audio files created in 'sample_audio/' directory\n")


def run_demo():
    """Run demo on sample audio."""
    print("="*60)
    print("Audio Intelligence MVP - Demo")
    print("="*60)
    print()
    
    # Generate sample audio if not exists
    if not os.path.exists("sample_audio/mixed_sample.wav"):
        generate_sample_audio()
    
    # Initialize pipeline
    print("Initializing pipeline...")
    pipeline = AudioIntelligencePipeline(
        target_sr=16000,
        whisper_model="base",
        device="cpu",
        min_segment_duration=0.5,  # 500ms minimum
        merge_gap_threshold=0.5     # Merge gaps < 0.5 seconds
    )
    print()
    
    # Process sample audio
    sample_file = "sample_audio/mixed_sample.wav"
    
    if os.path.exists(sample_file):
        print(f"Processing demo file: {sample_file}")
        results = pipeline.process_audio(sample_file)
        
        # Save results
        os.makedirs("outputs", exist_ok=True)
        pipeline.save_results(results, "outputs/demo_results.json")
        
        print("\n" + "="*60)
        print("Demo complete! Check outputs/demo_results.json for full results")
        print("="*60)
    else:
        print(f"Error: Sample file not found: {sample_file}")


if __name__ == "__main__":
    run_demo()
