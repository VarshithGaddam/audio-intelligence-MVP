"""
Audio Intelligence MVP - Main Entry Point
"""
import argparse
import os
import sys
from src.pipeline import AudioIntelligencePipeline


def main():
    parser = argparse.ArgumentParser(
        description="Audio Intelligence MVP - Separate music/speech, classify instruments, transcribe speech"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input audio file (WAV, MP3, etc.)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/results.json",
        help="Path to output JSON file (default: outputs/results.json)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size (default: base)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to run models on (default: auto-detect)"
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Target sample rate (default: 16000)"
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=0.5,
        help="Minimum segment duration in seconds (default: 0.5)"
    )
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=0.5,
        help="Merge segments with gaps smaller than this (default: 0.5)"
    )
    
    args = parser.parse_args()
    
    # Validate input file
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)
    
    # Create output directory
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    # Initialize pipeline
    pipeline = AudioIntelligencePipeline(
        target_sr=args.sample_rate,
        whisper_model=args.model,
        device=args.device,
        min_segment_duration=args.min_duration,
        merge_gap_threshold=args.merge_gap
    )
    
    # Process audio
    try:
        results = pipeline.process_audio(args.input)
        
        # Save results
        pipeline.save_results(results, args.output)
        
        # Print summary
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        summary = results['summary']
        print(f"Music segments: {summary['music_segments']}")
        print(f"Speech segments: {summary['speech_segments']}")
        print(f"Total music duration: {summary['total_music_duration']}s")
        print(f"Total speech duration: {summary['total_speech_duration']}s")
        
        if summary['detected_instruments']:
            print(f"Detected instruments: {', '.join(summary['detected_instruments'])}")
        
        if summary['full_transcription']:
            print(f"\nFull transcription:")
            print(f"  {summary['full_transcription']}")
        
        print("\n" + "="*60)
        print(f"✓ Complete! Results saved to: {args.output}")
        print("="*60)
        
    except Exception as e:
        print(f"\nError processing audio: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
