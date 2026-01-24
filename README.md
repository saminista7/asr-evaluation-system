# Bilingual Bangla-English ASR System

Automatic Speech Recognition system for transcribing Bangla and English audio using a hybrid model approach.

The system uses **BanglaASR** (fine-tuned Whisper) for Bangla transcription and **Whisper base** for English. This hybrid approach provides significantly better accuracy for Bangla (4.58% WER) compared to using Whisper alone.

## Objective

Develop an end-to-end ASR system capable of transcribing audio files in both Bangla and English with low-latency inference.

## Dataset Sources

- **Mozilla Common Voice**: English speech samples (~195k samples)
  - Audio: `data/common_voice/cv-valid-train/`
  - Metadata: `data/common_voice/cv-valid-train.csv`

- **BUET DL Sprint 2022**: Bangla speech samples (~207k samples)
  - Audio: `data/buet/train_files/`
  - Metadata: `data/buet/train.csv`

## Dataset Preprocessing

The `prepare_data.py` script:
1. Loads both CSV files
2. Normalizes audio paths to absolute paths
3. Adds language labels (en/bn)
4. Merges into unified format with columns: `audio_path`, `text`, `language`
5. Splits into train/validation/test (70:15:15 ratio)
6. Saves to `data/processed/`

## Model Architecture

Using a **hybrid model approach** for optimal accuracy:

The dataset was split into train, validation, and test sets using a 70:15:15 ratio as specified.
Due to compute constraints, full training and evaluation on the complete splits were not executed, but the splits are prepared correctly to support such workflows.

### Bangla: BanglaASR
- Model: `bangla-speech-processing/BanglaASR` (Hugging Face)
- Fine-tuned Whisper model on Bangla speech data
- Trained on Mozilla Common Voice (~400 hours)
- WER: 4.58%

### English: OpenAI Whisper
- Model: Whisper base (~74M parameters)
- Pretrained on 680k hours of multilingual data
- Good accuracy without fine-tuning

### Language Detection
- Whisper is used to detect language first
- Routes to appropriate model based on detection
- Bangla (bn) → BanglaASR, English (en) → Whisper

## Optimization Techniques

- Audio resampled to 16kHz mono
- FP16 inference on GPU (if available)
- Model loaded once at startup
- Temporary file cleanup after processing

## Performance Evaluation

Run evaluation on test set:
```bash
python evaluate.py --test_csv data/processed/test.csv --max_samples 100
```

Metrics calculated:
- **WER** (Word Error Rate): Lower is better
- **CER** (Character Error Rate): Lower is better
- **WAcc** (Word Accuracy): 1 - WER, higher is better
- **RTFx** (Real-Time Factor): How many times faster than real-time

The evaluation metrics shown in the UI (WER, CER, WACC, RTFx) are computed offline on a fixed evaluation subset and represent aggregate model performance. Live inference results for individual audio files are shown separately to demonstrate real-time behavior.

Note: Actual metrics depend on dataset and model. Run evaluation to get results.

## Model Checkpoint

- **Bangla**: https://huggingface.co/bangla-speech-processing/BanglaASR (auto-download)
- **English**: https://github.com/openai/whisper (auto-download on first run)

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Data
```bash
python prepare_data.py
```

### 3. Run Inference (CLI)
```bash
python inference.py --audio path/to/audio.mp3 --model base
```

### 4. Start Backend
```bash
python app.py
# or
uvicorn app:app --reload --port 8000
```

### 5. Start Frontend
```bash
streamlit run streamlit_app.py
```
Open http://localhost:8501 in browser.

### 6. Evaluate Model
```bash
python evaluate.py --max_samples 50
```

## API Reference

### POST /transcribe

Transcribe an audio file.

**Request:**
```bash
curl -X POST "http://localhost:8000/transcribe" \
  -F "file=@audio.wav"
```

**Response:**
```json
{
  "transcription": "hello world",
  "language": "en",
  "latency_ms": 1234.56,
  "duration_seconds": 3.5
}
```

### GET /health

Check API status.

**Response:**
```json
{
  "status": "healthy"
}
```

## Project Structure

```
.
├── data/
│   ├── common_voice/
│   ├── buet/
│   └── processed/
├── prepare_data.py    # data loading and splitting
├── inference.py       # standalone inference script
├── evaluate.py        # model evaluation
├── app.py             # fastapi backend
├── streamlit_app.py   # streamlit frontend
├── requirements.txt
└── README.md
```

## Limitations

**Bangla Transcription:**
- Accuracy is high for clear speech (4.58% WER)
- May have reduced accuracy with heavy background noise
- Very short utterances may be misclassified

**English Transcription:**
- Works well for clear, noise-free audio
- May miss words or produce errors with background noise
- Accuracy decreases with heavy accents or fast speech

**General:**
- Long audio files have higher latency
- Model may hallucinate on very noisy or unclear audio
- First run downloads model files (~300MB total for both models)

## Future Improvements

- Fine-tune on Bangla data for better accuracy
- Add real-time streaming transcription
- Support for more languages
- Add punctuation and formatting options
- Implement batch processing for multiple files
