# inference script for bilingual asr using pretrained whisper
# accepts audio file, returns transcription, language, and latency

import argparse
import time
import os

import whisper
import torch
import librosa
import numpy as np


def load_model(model_name="base"):
    # load pretrained whisper model
    # using base model for balance between speed and accuracy
    print(f"loading whisper {model_name} model...")
    model = whisper.load_model(model_name)
    print("model loaded")
    return model


def preprocess_audio(audio_path):
    # load and preprocess audio to mono 16khz
    # whisper expects 16khz sample rate
    print(f"loading audio: {audio_path}")
    
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"audio file not found: {audio_path}")
    
    # load audio and resample to 16khz
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)
    
    # normalize audio
    audio = audio / np.max(np.abs(audio) + 1e-8)
    
    print(f"  duration: {len(audio) / sr:.2f}s")
    return audio


def transcribe(model, audio):
    # run inference and measure time
    start_time = time.time()
    
    # first pass: detect language
    audio_tensor = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio_tensor).to(model.device)
    _, probs = model.detect_language(mel)
    detected_lang = max(probs, key=probs.get)
    
    # second pass: transcribe with detected language
    # this forces proper script output for bangla
    result = model.transcribe(
        audio,
        task="transcribe",
        language=detected_lang,
        fp16=torch.cuda.is_available()
    )
    
    end_time = time.time()
    latency_ms = (end_time - start_time) * 1000
    
    return {
        "transcription": result["text"].strip(),
        "language": detected_lang,
        "latency_ms": round(latency_ms, 2)
    }


def run_inference(audio_path, model_name="base"):
    # main inference function
    model = load_model(model_name)
    audio = preprocess_audio(audio_path)
    result = transcribe(model, audio)
    return result


def main():
    parser = argparse.ArgumentParser(description="bilingual asr inference")
    parser.add_argument(
        "--audio", 
        type=str, 
        required=True,
        help="path to audio file (.wav, .mp3, etc.)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="whisper model size (default: base)"
    )
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("bilingual asr inference")
    print("=" * 50)
    
    result = run_inference(args.audio, args.model)
    
    print("\n" + "=" * 50)
    print("results:")
    print("=" * 50)
    print(f"transcription: {result['transcription']}")
    print(f"language: {result['language']}")
    print(f"latency: {result['latency_ms']} ms")
    
    return result


if __name__ == "__main__":
    main()
