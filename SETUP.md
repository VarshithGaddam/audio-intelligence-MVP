# Setup Guide

## Prerequisites

- Python 3.8 or higher
- pip package manager
- 4GB RAM minimum (8GB recommended)
- Optional: CUDA-capable GPU for faster processing

## Installation

### 1. Clone or Download the Project

```bash
cd audio-intelligence-mvp
```

### 2. Create Virtual Environment (Recommended)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: This will install several large packages including PyTorch and Whisper. Installation may take 5-10 minutes.

### 4. Verify Installation

```bash
python -c "import torch; import whisper; import librosa; print('All dependencies installed successfully!')"
```

## Quick Start

### Run Demo

```bash
python demo.py
```

This will:
1. Generate sample audio files
2. Process them through the pipeline
3. Save results to `outputs/demo_results.json`

### Process Your Own Audio

```bash
python main.py --input path/to/your/audio.wav --output results.json
```

### Command Line Options

```bash
python main.py --help
```

Options:
- `--input`: Path to input audio file (required)
- `--output`: Path to output JSON file (default: outputs/results.json)
- `--model`: Whisper model size - tiny/base/small/medium/large (default: base)
- `--device`: Device to use - cuda/cpu (default: auto-detect)
- `--sample-rate`: Target sample rate (default: 16000)

### Examples

**Fast processing with tiny model:**
```bash
python main.py --input audio.wav --model tiny
```

**High accuracy with small model:**
```bash
python main.py --input audio.wav --model small
```

**GPU acceleration:**
```bash
python main.py --input audio.wav --device cuda
```

## Troubleshooting

### Issue: "No module named 'whisper'"

**Solution:**
```bash
pip install openai-whisper
```

### Issue: "CUDA out of memory"

**Solution:**
Use a smaller model or CPU:
```bash
python main.py --input audio.wav --model tiny --device cpu
```

### Issue: "Audio file not found"

**Solution:**
Ensure the file path is correct and the file format is supported (WAV, MP3, FLAC, etc.)

### Issue: Slow processing

**Solutions:**
1. Use smaller Whisper model: `--model tiny`
2. Use GPU if available: `--device cuda`
3. Process shorter audio segments
4. Close other applications to free up resources

### Issue: "InaSpeechSegmenter not found"

**Solution:**
This is optional. The system will use the built-in heuristic segmenter. To install:
```bash
pip install inaSpeechSegmenter
```

## Performance Tips

### For Speed
- Use `--model tiny` (fastest, lower accuracy)
- Use GPU with `--device cuda`
- Process shorter audio files (<5 minutes)

### For Accuracy
- Use `--model small` or `--model medium`
- Ensure audio quality is good (16kHz+, low noise)
- Use longer segments (>2 seconds)

### For Memory Efficiency
- Use `--model tiny` or `--model base`
- Process files <30 minutes
- Close other applications

## Testing

### Run Unit Tests (if implemented)
```bash
python -m pytest tests/
```

### Test with Sample Audio
```bash
python demo.py
```

### Validate Output
```bash
python -c "import json; print(json.dumps(json.load(open('outputs/demo_results.json')), indent=2))"
```

## Project Structure

```
audio-intelligence-mvp/
├── README.md              # Project overview
├── SETUP.md              # This file
├── ARCHITECTURE.md       # System design details
├── EVALUATION.md         # Trade-offs and analysis
├── requirements.txt      # Python dependencies
├── main.py              # CLI entry point
├── demo.py              # Demo script
├── src/
│   ├── __init__.py
│   ├── preprocessor.py   # Audio loading
│   ├── segmenter.py      # Music/speech separation
│   ├── instrument_classifier.py  # Instrument detection
│   ├── transcriber.py    # Speech-to-text
│   └── pipeline.py       # End-to-end orchestration
├── sample_audio/         # Generated test files
├── outputs/              # Results directory
└── models/              # Cached model weights
```

## Next Steps

1. **Read the Documentation**
   - `README.md` for overview
   - `ARCHITECTURE.md` for system design
   - `EVALUATION.md` for trade-offs

2. **Run the Demo**
   ```bash
   python demo.py
   ```

3. **Test with Your Audio**
   ```bash
   python main.py --input your_audio.wav
   ```

4. **Explore the Code**
   - Start with `src/pipeline.py` to understand the flow
   - Check individual modules for details

5. **Customize**
   - Modify thresholds in `src/segmenter.py`
   - Add new instrument classes in `src/instrument_classifier.py`
   - Adjust Whisper parameters in `src/transcriber.py`

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Review the documentation files
3. Examine the code comments
4. Test with the demo script first

## License

This is an MVP project for educational/assignment purposes.
