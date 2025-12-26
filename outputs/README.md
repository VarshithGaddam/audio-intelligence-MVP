# Outputs Directory

This directory contains the results from processing audio files.

## Files

- **demo_results.json** - Results from running `demo.py`
- **results.json** - Default output from `main.py`
- Other JSON files as specified with `--output` parameter

## Output Format

Each JSON file contains:

```json
{
  "audio_file": "path/to/audio.wav",
  "audio_info": {
    "duration_seconds": 5.0,
    "sample_rate": 16000,
    "num_samples": 80000,
    "channels": 1
  },
  "total_segments": 3,
  "segments": [
    {
      "segment_id": 1,
      "type": "music",
      "start_time": 0.0,
      "end_time": 2.1,
      "duration": 2.1,
      "instruments": [
        {"instrument": "piano", "confidence": 0.42}
      ]
    },
    {
      "segment_id": 2,
      "type": "speech",
      "start_time": 2.1,
      "end_time": 3.8,
      "duration": 1.7,
      "transcription": {
        "text": "Transcribed text...",
        "language": "en",
        "segments": [...]
      }
    }
  ],
  "summary": {
    "music_segments": 1,
    "speech_segments": 1,
    "total_music_duration": 2.1,
    "total_speech_duration": 1.7,
    "detected_instruments": ["piano"],
    "full_transcription": "Transcribed text..."
  }
}
```

## Usage

Results are automatically saved here when you run:

```bash
python demo.py
# Saves to: outputs/demo_results.json

python main.py --input audio.wav
# Saves to: outputs/results.json

python main.py --input audio.wav --output custom_name.json
# Saves to: outputs/custom_name.json
```

## Viewing Results

**Windows:**
```bash
type outputs\demo_results.json
```

**Linux/Mac:**
```bash
cat outputs/demo_results.json
```

**Pretty Print:**
```bash
python -m json.tool outputs/demo_results.json
```
