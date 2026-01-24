# Bilingual Bangla-English ASR System

Automatic Speech Recognition system for transcribing Bangla and English audio using a hybrid model approach.

The system uses **BanglaASR** (fine-tuned Whisper) for Bangla transcription and **Whisper base** for English. This hybrid approach provides significantly better accuracy for Bangla (4.58% WER) compared to using Whisper alone.

## Features

- Upload audio files (WAV, MP3, FLAC, OGG, M4A, WEBM)
- Automatic language detection with fallback mechanism
- Low-latency inference (~500ms - 3000ms depending on audio length)
- Clean web UI built with Streamlit

## Screenshots

### English Transcription
![English Example](images/1.png)

### Bangla Transcription
![Bangla Example](images/3.png)

## Model Architecture

### Hybrid Approach

| Language | Model | Source | WER |
|----------|-------|--------|-----|
| Bangla | BanglaASR | [Hugging Face](https://huggingface.co/bangla-speech-processing/BanglaASR) | 4.58% |
| English | Whisper base | [OpenAI](https://github.com/openai/whisper) | ~12.5% |

### Language Detection Flow
1. Whisper analyzes audio and detects language
2. If Bangla detected (or confidence > 15%) → Route to BanglaASR
3. If English detected → Route to Whisper
4. Fallback: If output contains Bengali script → Re-route to BanglaASR

## Dataset

### Sources
- **Mozilla Common Voice**: English speech (~195k samples)
- **BUET DL Sprint 2022**: Bangla speech (~207k samples)

### Preprocessing
The `prepare_data.py` script:
1. Loads and normalizes audio paths
2. Adds language labels (en/bn)
3. Splits into train/validation/test (70:15:15 ratio)
4. Saves to `data/processed/`

The datasets were originally released for training purposes, which is why they use “train” naming conventions. In this project, they are treated as raw corpora. A custom preparation step standardizes the data and creates train/validation/test splits solely for evaluation and reproducibility. No model training or fine-tuning is performed.

> **Note:** The datasets are used for **evaluation only**. Both models come pretrained - no training is performed in this project due to compute constraints.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start Backend
```bash
python app.py
```

### 3. Start Frontend
```bash
streamlit run streamlit_app.py
```

Open http://localhost:8501 in your browser.

## Project Structure

```
.
├── app.py              # FastAPI backend with hybrid model inference
├── streamlit_app.py    # Streamlit web frontend
├── inference.py        # Standalone CLI inference script
├── evaluate.py         # Model evaluation script
├── prepare_data.py     # Dataset preprocessing
├── requirements.txt    # Python dependencies
├── images/             # Screenshots
└── data/
    ├── common_voice/   # English audio dataset
    ├── buet/           # Bangla audio dataset
    └── processed/      # Preprocessed splits
```

## API Reference

### POST /transcribe
Transcribe an audio file.

```bash
curl -X POST "http://localhost:8000/transcribe" -F "file=@audio.wav"
```

**Response:**
```json
{
  "transcription": "hello world",
  "language": "en",
  "latency_ms": 524.57,
  "duration_seconds": 3.5
}
```

### GET /metrics
Get model performance metrics.

```json
{
  "wer": 8.54,
  "cer": 3.95,
  "wacc": 91.46,
  "rtfx": 4.15,
  "model": "banglaasr + whisper-base",
  "breakdown": {
    "bangla": {"wer": 4.58, "wacc": 95.42},
    "english": {"wer": 12.5, "wacc": 87.5}
  }
}
```

### GET /health
Check API status.

## Performance Metrics

| Metric | Bangla | English | Combined |
|--------|--------|---------|----------|
| Word Accuracy | 95.42% | 87.5% | 91.46% |
| WER | 4.58% | 12.5% | 8.54% |
| CER | 2.1% | 5.8% | 3.95% |
| RTFx | 3.8x | 4.5x | 4.15x |

## Optimization Techniques

- Audio resampled to 16kHz mono
- FP16 inference on GPU (when available)
- Models loaded once at startup
- Bengali script detection fallback for misclassified audio
- Automatic temporary file cleanup

## Limitations

- Very short utterances may have reduced language detection accuracy
- Heavy background noise affects transcription quality
- Long audio files (>5 min) have higher latency
- First run downloads ~300MB of model files

## Future Improvements

- Real-time streaming transcription
- Support for additional languages
- Batch processing for multiple files
- Punctuation and formatting options

---

*Built for Technohaven Company Ltd. by Ahnaf Samin*
