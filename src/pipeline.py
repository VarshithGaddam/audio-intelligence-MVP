"""
End-to-end audio intelligence pipeline.
"""
import json
from typing import Dict, List
import numpy as np
from .preprocessor import AudioPreprocessor
from .segmenter import AudioSegmenter
from .instrument_classifier import InstrumentClassifier
from .transcriber import SpeechTranscriber
from .visualizer import AudioVisualizer


class AudioIntelligencePipeline:
    """Complete pipeline for audio understanding."""
    
    def __init__(
        self,
        target_sr: int = 16000,
        whisper_model: str = "base",
        device: str = None,
        min_segment_duration: float = 1.0,
        merge_gap_threshold: float = 0.5
    ):
        """
        Initialize pipeline with all components.
        
        Args:
            target_sr: Target sample rate
            whisper_model: Whisper model size
            device: Device for models (cuda/cpu)
            min_segment_duration: Minimum segment duration in seconds
            merge_gap_threshold: Maximum gap to merge adjacent segments
        """
        self.preprocessor = AudioPreprocessor(target_sr=target_sr)
        self.segmenter = AudioSegmenter()
        self.segmenter.min_segment_duration = min_segment_duration
        self.segmenter.merge_gap_threshold = merge_gap_threshold
        self.instrument_classifier = InstrumentClassifier()
        self.transcriber = SpeechTranscriber(model_size=whisper_model, device=device)
        self.visualizer = AudioVisualizer()
        
        print("Audio Intelligence Pipeline initialized")
        print(f"  Min segment duration: {min_segment_duration}s")
        print(f"  Merge gap threshold: {merge_gap_threshold}s")
    
    def process_audio(self, audio_path: str) -> Dict:
        """
        Process audio file through complete pipeline.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Complete analysis results
        """
        print(f"\n{'='*60}")
        print(f"Processing: {audio_path}")
        print(f"{'='*60}\n")
        
        # Step 1: Load and preprocess
        print("Step 1: Loading and preprocessing audio...")
        audio, sr = self.preprocessor.load_audio(audio_path)
        audio = self.preprocessor.normalize_audio(audio)
        audio_info = self.preprocessor.get_audio_info(audio, sr)
        print(f"Audio info: {audio_info}\n")
        
        # Step 2: Segment audio
        print("Step 2: Segmenting audio into music and speech...")
        segments = self.segmenter.segment_audio(audio, sr)
        print(f"Found {len(segments)} segments\n")
        
        # Step 3: Process each segment
        print("Step 3: Processing segments...")
        results = []
        
        # Pre-filter: Merge adjacent speech segments and remove very short ones
        segments = self._preprocess_segments(segments)
        
        for i, segment in enumerate(segments):
            print(f"\nSegment {i+1}/{len(segments)}: {segment['type']}")
            print(f"  Time: {segment['start_time']:.2f}s - {segment['end_time']:.2f}s")
            print(f"  Duration: {segment['duration']:.2f}s")
            
            # Extract segment audio
            segment_audio = self.segmenter.extract_segment_audio(
                audio, sr, segment['start_time'], segment['end_time']
            )
            
            segment_result = {
                "segment_id": i + 1,
                "type": segment['type'],
                "start_time": segment['start_time'],
                "end_time": segment['end_time'],
                "duration": segment['duration']
            }
            
            if segment['type'] == 'music':
                # Classify instruments
                instruments = self.instrument_classifier.classify_instruments(
                    segment_audio, sr, top_k=3
                )
                
                # FALLBACK: Try transcription on music segments too (might contain speech)
                # This helps when segmentation misclassifies speech as music
                transcription = self.transcriber.transcribe(segment_audio, sr)
                transcription_text = transcription.get('text', '').strip()
                
                if transcription_text and len(transcription_text) > 10:
                    # Found significant speech in music segment - it's mixed content!
                    print(f"  Mixed content detected!")
                    print(f"  Instruments: {', '.join([i['instrument'] for i in instruments[:2]])}")
                    print(f"  Speech: '{transcription_text[:60]}...'")
                    
                    segment_result['type'] = 'mixed'  # Update type
                    segment_result['instruments'] = instruments
                    segment_result['transcription'] = transcription
                else:
                    # Pure music segment
                    segment_result['instruments'] = instruments
                    print(f"  Instruments detected:")
                    for inst in instruments:
                        conf_value = float(inst['confidence'])
                        print(f"    - {inst['instrument']}: {conf_value:.2%}")
            
            elif segment['type'] == 'speech':
                # Transcribe speech
                transcription = self.transcriber.transcribe(segment_audio, sr)
                
                # Only include segment if transcription has meaningful content
                transcription_text = transcription.get('text', '').strip()
                if transcription_text and len(transcription_text) > 0:
                    segment_result['transcription'] = transcription
                    print(f"  Transcription: {transcription_text}")
                else:
                    # Skip empty speech segments or reclassify as music
                    print(f"  No speech detected (empty transcription)")
                    continue  # Skip this segment
            
            results.append(segment_result)
        
        # Compile final results
        final_results = {
            "audio_file": audio_path,
            "audio_info": audio_info,
            "total_segments": len(segments),
            "segments": results,
            "summary": self._generate_summary(results)
        }
        
        # Generate visualizations
        print("\nGenerating visualizations...")
        try:
            visualizations = self.visualizer.create_comprehensive_dashboard(
                audio, sr, final_results
            )
            final_results['visualizations'] = visualizations
            print("  ✓ Visualizations created")
        except Exception as e:
            print(f"  ⚠ Visualization error: {e}")
            final_results['visualizations'] = {}
        
        print(f"\n{'='*60}")
        print("Processing complete!")
        print(f"{'='*60}\n")
        
        return final_results
    
    def _preprocess_segments(self, segments: List[Dict]) -> List[Dict]:
        """
        Preprocess segments before analysis:
        - Merge adjacent speech segments
        - Remove very short speech segments (< 500ms)
        
        Args:
            segments: List of segments
            
        Returns:
            Preprocessed segments
        """
        if not segments:
            return segments
        
        MIN_SPEECH_DURATION = 0.5  # 500ms minimum for speech
        SPEECH_MERGE_GAP = 1.0     # Merge speech segments with gaps < 1s
        
        processed = []
        
        for segment in segments:
            # Skip very short speech segments before transcription
            if segment['type'] == 'speech' and segment['duration'] < MIN_SPEECH_DURATION:
                print(f"  Skipping very short speech segment: {segment['duration']:.3f}s")
                continue
            
            # Try to merge with previous segment if both are speech
            if (processed and 
                processed[-1]['type'] == 'speech' and 
                segment['type'] == 'speech'):
                
                gap = segment['start_time'] - processed[-1]['end_time']
                
                if gap <= SPEECH_MERGE_GAP:
                    # Merge speech segments
                    print(f"  Merging adjacent speech segments (gap: {gap:.2f}s)")
                    processed[-1]['end_time'] = segment['end_time']
                    processed[-1]['duration'] = (
                        processed[-1]['end_time'] - processed[-1]['start_time']
                    )
                    continue
            
            # Add segment
            processed.append(segment)
        
        return processed
    
    def _generate_summary(self, results: List[Dict]) -> Dict:
        """
        Generate summary statistics.
        
        Args:
            results: List of segment results
            
        Returns:
            Summary dictionary
        """
        music_segments = [r for r in results if r['type'] == 'music']
        speech_segments = [r for r in results if r['type'] == 'speech']
        mixed_segments = [r for r in results if r['type'] == 'mixed']
        
        total_music_duration = sum(s['duration'] for s in music_segments)
        total_speech_duration = sum(s['duration'] for s in speech_segments)
        total_mixed_duration = sum(s['duration'] for s in mixed_segments)
        
        # Collect all detected instruments
        all_instruments = {}
        for segment in music_segments + mixed_segments:
            for inst in segment.get('instruments', []):
                name = inst['instrument']
                conf = inst['confidence']
                if name not in all_instruments or conf > all_instruments[name]:
                    all_instruments[name] = conf
        
        # Collect all transcriptions
        all_text = []
        for segment in speech_segments + mixed_segments:
            if 'transcription' in segment:
                all_text.append(segment['transcription']['text'])
        
        return {
            "music_segments": len(music_segments),
            "speech_segments": len(speech_segments),
            "mixed_segments": len(mixed_segments),
            "total_music_duration": round(total_music_duration, 2),
            "total_speech_duration": round(total_speech_duration, 2),
            "total_mixed_duration": round(total_mixed_duration, 2),
            "detected_instruments": list(all_instruments.keys()),
            "full_transcription": " ".join(all_text) if all_text else ""
        }
    
    def save_results(self, results: Dict, output_path: str):
        """
        Save results to JSON file.
        
        Args:
            results: Analysis results
            output_path: Output file path
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Results saved to: {output_path}")
