# evaluation script for asr model
# calculates wer, cer, rtfx, and wacc metrics on test set
# optional mlflow logging for experiment tracking

import argparse
import os
import time
import pandas as pd
from jiwer import wer, cer
import whisper
import librosa
import numpy as np
import torch


def load_model(model_name="base"):
    print(f"loading whisper {model_name} model...")
    model = whisper.load_model(model_name)
    return model


def transcribe_audio(model, audio_path):
    # load audio
    if not os.path.exists(audio_path):
        return None, 0
    
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)
    audio = audio / (np.max(np.abs(audio)) + 1e-8)
    duration = len(audio) / sr
    
    # run inference
    start = time.time()
    result = model.transcribe(
        audio,
        task="transcribe",
        language=None,
        fp16=torch.cuda.is_available()
    )
    elapsed = time.time() - start
    
    return result["text"].strip(), duration, elapsed


def calculate_metrics(references, hypotheses, durations, inference_times):
    # calculate all metrics
    
    # filter out empty pairs
    valid_pairs = [(r, h, d, t) for r, h, d, t in zip(references, hypotheses, durations, inference_times) if r and h]
    
    if not valid_pairs:
        return None
    
    refs = [p[0] for p in valid_pairs]
    hyps = [p[1] for p in valid_pairs]
    durs = [p[2] for p in valid_pairs]
    times = [p[3] for p in valid_pairs]
    
    # wer - word error rate
    word_error_rate = wer(refs, hyps)
    
    # cer - character error rate
    char_error_rate = cer(refs, hyps)
    
    # wacc - word accuracy (1 - wer)
    word_accuracy = 1.0 - word_error_rate
    
    # rtfx - inverse real time factor (how many times faster than real-time)
    # rtfx = audio_duration / inference_time
    total_duration = sum(durs)
    total_time = sum(times)
    rtfx = total_duration / total_time if total_time > 0 else 0
    
    return {
        "wer": round(word_error_rate * 100, 2),
        "cer": round(char_error_rate * 100, 2),
        "wacc": round(word_accuracy * 100, 2),
        "rtfx": round(rtfx, 2),
        "samples_evaluated": len(valid_pairs),
        "total_audio_seconds": round(total_duration, 2),
        "total_inference_seconds": round(total_time, 2)
    }


def evaluate(test_csv, model_name="base", max_samples=None):
    # load test data
    print(f"loading test data from {test_csv}...")
    df = pd.read_csv(test_csv)
    
    if max_samples:
        df = df.head(max_samples)
        print(f"evaluating on {len(df)} samples (limited)")
    else:
        print(f"evaluating on {len(df)} samples")
    
    # load model
    model = load_model(model_name)
    
    # run evaluation
    references = []
    hypotheses = []
    durations = []
    inference_times = []
    
    for idx, row in df.iterrows():
        audio_path = row["audio_path"]
        reference = row["text"]
        
        if idx % 10 == 0:
            print(f"  processing {idx + 1}/{len(df)}...")
        
        result = transcribe_audio(model, audio_path)
        if result[0] is None:
            continue
        
        hypothesis, duration, elapsed = result
        
        references.append(reference.lower())
        hypotheses.append(hypothesis.lower())
        durations.append(duration)
        inference_times.append(elapsed)
    
    # calculate metrics
    print("\ncalculating metrics...")
    metrics = calculate_metrics(references, hypotheses, durations, inference_times)
    
    return metrics, model_name


def log_to_mlflow(metrics, model_name, mlflow_uri=None):
    # log evaluation results to mlflow
    import mlflow
    
    # set tracking uri if provided
    if mlflow_uri:
        mlflow.set_tracking_uri(mlflow_uri)
    
    # set experiment name
    mlflow.set_experiment("asr-evaluation")
    
    with mlflow.start_run():
        # log parameters
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("samples_evaluated", metrics["samples_evaluated"])
        
        # log metrics
        mlflow.log_metric("wer", metrics["wer"])
        mlflow.log_metric("cer", metrics["cer"])
        mlflow.log_metric("wacc", metrics["wacc"])
        mlflow.log_metric("rtfx", metrics["rtfx"])
        mlflow.log_metric("total_audio_seconds", metrics["total_audio_seconds"])
        mlflow.log_metric("total_inference_seconds", metrics["total_inference_seconds"])
        
        # log model info as artifact
        model_info = {
            "model_name": model_name,
            "model_type": "whisper",
            "framework": "openai-whisper"
        }
        
        # save model info to temp file and log
        import json
        import tempfile
        
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(model_info, f, indent=2)
            temp_path = f.name
        
        mlflow.log_artifact(temp_path, "model_info")
        os.remove(temp_path)
        
        # register model if wacc is good (above 80%)
        if metrics["wacc"] >= 80.0:
            print(f"registering model with wacc {metrics['wacc']}%...")
            mlflow.register_model(
                f"runs:/{mlflow.active_run().info.run_id}/model_info",
                "asr-whisper"
            )
        
        run_id = mlflow.active_run().info.run_id
        print(f"mlflow run logged: {run_id}")
    
    return run_id


def main():
    parser = argparse.ArgumentParser(description="evaluate asr model")
    parser.add_argument(
        "--test_csv",
        type=str,
        default="data/processed/test.csv",
        help="path to test csv file"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="base",
        help="whisper model size"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="max samples to evaluate (for quick testing)"
    )
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="enable mlflow logging"
    )
    parser.add_argument(
        "--mlflow_uri",
        type=str,
        default="http://localhost:5000",
        help="mlflow tracking server uri"
    )
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("asr model evaluation")
    print("=" * 50)
    
    metrics, model_name = evaluate(args.test_csv, args.model, args.max_samples)
    
    if metrics:
        print("\n" + "=" * 50)
        print("results:")
        print("=" * 50)
        print(f"wer (word error rate): {metrics['wer']}%")
        print(f"cer (character error rate): {metrics['cer']}%")
        print(f"wacc (word accuracy): {metrics['wacc']}%")
        print(f"rtfx (real-time factor): {metrics['rtfx']}x")
        print(f"samples evaluated: {metrics['samples_evaluated']}")
        print(f"total audio: {metrics['total_audio_seconds']}s")
        print(f"total inference: {metrics['total_inference_seconds']}s")
        
        # log to mlflow if enabled
        if args.mlflow:
            print("\n" + "=" * 50)
            print("logging to mlflow...")
            print("=" * 50)
            log_to_mlflow(metrics, model_name, args.mlflow_uri)
    else:
        print("evaluation failed - no valid samples")


if __name__ == "__main__":
    main()
