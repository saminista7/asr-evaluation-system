# fine-tuning whisper for bilingual asr (english + bangla)
# uses huggingface transformers with seq2seq training
# optimized for rtx 3060 8gb vram with lazy data loading
# time-bounded assessment: 500 steps, ~90 min runtime

import os
import argparse
import torch
import pandas as pd
import librosa
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from torch.utils.data import Dataset as TorchDataset

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from transformers.trainer_utils import get_last_checkpoint
from jiwer import wer as compute_wer

# paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "finetune")
OUTPUT_DIR = os.path.join(BASE_DIR, "models", "finetuned-whisper-assessment")


class LazyASRDataset(TorchDataset):
    # lazy loading dataset that loads audio on-the-fly
    # avoids memory issues with large datasets
    
    def __init__(self, csv_path, processor, max_samples=None):
        self.processor = processor
        self.df = pd.read_csv(csv_path)
        
        if max_samples:
            self.df = self.df.head(max_samples)
        
        # validate paths exist (quick check)
        valid_mask = self.df["audio_path"].apply(os.path.exists)
        invalid_count = (~valid_mask).sum()
        if invalid_count > 0:
            print(f"  warning: {invalid_count} files not found, filtering...")
            self.df = self.df[valid_mask].reset_index(drop=True)
        
        print(f"  dataset size: {len(self.df)} samples")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = row["audio_path"]
        text = row["text"]
        
        # load audio
        try:
            audio, sr = librosa.load(audio_path, sr=16000, mono=True)
            audio = audio / (np.max(np.abs(audio)) + 1e-8)
        except Exception as e:
            # return empty sample on error
            audio = np.zeros(16000)
            text = ""
        
        # trim or pad to 30 seconds max (whisper limit)
        max_len = 30 * 16000
        if len(audio) > max_len:
            audio = audio[:max_len]
        
        # extract features
        input_features = self.processor.feature_extractor(
            audio,
            sampling_rate=16000,
            return_tensors="np"
        ).input_features[0]
        
        # tokenize text
        labels = self.processor.tokenizer(text).input_ids
        
        return {
            "input_features": input_features,
            "labels": labels
        }


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    # data collator for whisper fine-tuning
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # split inputs and labels
        input_features = [{"input_features": f["input_features"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # replace padding with -100 to ignore in loss
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # remove bos token if present
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def compute_metrics(pred, processor):
    # compute wer for evaluation using jiwer
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    # replace -100 with pad token
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    # compute WER using jiwer
    wer_score = compute_wer(label_str, pred_str)
    return {"wer": wer_score}


def main():
    parser = argparse.ArgumentParser(description="fine-tune whisper for bilingual asr")
    parser.add_argument("--model_name", type=str, default="openai/whisper-small", help="pretrained model")
    parser.add_argument("--train_csv", type=str, default=None, help="training csv path")
    parser.add_argument("--val_csv", type=str, default=None, help="validation csv path")
    parser.add_argument("--output_dir", type=str, default=None, help="output directory")
    parser.add_argument("--max_train_samples", type=int, default=None, help="limit train samples")
    parser.add_argument("--max_val_samples", type=int, default=None, help="limit val samples")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size per device (2 for 8GB VRAM)")
    parser.add_argument("--gradient_accumulation", type=int, default=1, help="gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="learning rate")
    parser.add_argument("--warmup_steps", type=int, default=50, help="warmup steps")
    parser.add_argument("--max_steps", type=int, default=500, help="max training steps")
    parser.add_argument("--eval_steps", type=int, default=500, help="evaluation frequency (ignored if no_eval)")
    parser.add_argument("--save_steps", type=int, default=500, help="checkpoint frequency")
    parser.add_argument("--logging_steps", type=int, default=50, help="logging frequency")
    parser.add_argument("--no_eval", action="store_true", default=True, help="disable in-training evaluation")
    parser.add_argument("--fp16", action="store_true", help="use mixed precision")
    parser.add_argument("--resume", action="store_true", help="resume from checkpoint")
    
    args = parser.parse_args()
    
    # set default paths
    train_csv = args.train_csv or os.path.join(DATA_DIR, "train.csv")
    val_csv = args.val_csv or os.path.join(DATA_DIR, "val.csv")
    output_dir = args.output_dir or OUTPUT_DIR
    
    print("=" * 60)
    print("whisper fine-tuning for bilingual asr")
    print("=" * 60)
    print(f"model: {args.model_name}")
    print(f"train csv: {train_csv}")
    print(f"val csv: {val_csv}")
    print(f"output: {output_dir}")
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    if torch.cuda.is_available():
        print(f"gpu: {torch.cuda.get_device_name(0)}")
        print(f"vram: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()
    
    # load processor and model
    print("loading pretrained model and processor...")
    processor = WhisperProcessor.from_pretrained(args.model_name)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_name)
    
    # configure for multilingual
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False
    
    # note: gradient checkpointing disabled due to backward pass error
    # using smaller batch size instead for memory efficiency
    
    print("  model loaded successfully")
    
    # prepare datasets with lazy loading
    print("\npreparing datasets (lazy loading)...")
    print("loading train dataset...")
    train_dataset = LazyASRDataset(train_csv, processor, args.max_train_samples)
    print("loading val dataset...")
    val_dataset = LazyASRDataset(val_csv, processor, args.max_val_samples)
    
    print(f"\nprepared datasets:")
    print(f"  train: {len(train_dataset)} samples")
    print(f"  val: {len(val_dataset)} samples")
    
    # data collator
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )
    
    def compute_metrics_fn(pred):
        return compute_metrics(pred, processor)
    
    # training arguments - optimized for 8gb vram and time-bounded assessment
    # no_eval=True disables expensive in-training evaluation (saves ~70-80% time)
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        fp16=args.fp16 and torch.cuda.is_available(),
        eval_strategy="no" if args.no_eval else "steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        load_best_model_at_end=False,  # disabled when no eval
        predict_with_generate=True,
        generation_max_length=225,
        report_to=["tensorboard"],
        push_to_hub=False,
        dataloader_num_workers=0,  # 0 for lazy loading on windows
        remove_unused_columns=False,
        disable_tqdm=False,
    )
    
    # create trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        processing_class=processor.feature_extractor,
    )
    
    # check for existing checkpoint
    last_checkpoint = None
    if args.resume and os.path.isdir(output_dir):
        last_checkpoint = get_last_checkpoint(output_dir)
        if last_checkpoint:
            print(f"\nresuming from checkpoint: {last_checkpoint}")
    
    # train
    print("\n" + "=" * 60)
    print("starting training...")
    print("=" * 60)
    
    trainer.train(resume_from_checkpoint=last_checkpoint)
    
    # save final model
    print("\nsaving final model...")
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    
    print(f"\nmodel saved to: {output_dir}")
    
    # final evaluation (only if we have val data)
    print("\n" + "=" * 60)
    print("final evaluation...")
    print("=" * 60)
    
    try:
        eval_results = trainer.evaluate()
        print(f"validation wer: {eval_results.get('eval_wer', 'N/A')}")
    except Exception as e:
        print(f"evaluation skipped or failed: {e}")
        print("run evaluate.py manually for detailed metrics")
    
    print("\ntraining complete!")
    print("\nnext steps:")
    print(f"  1. check tensorboard logs: tensorboard --logdir {output_dir}")
    print(f"  2. run evaluation: python evaluate.py --model {output_dir}")


if __name__ == "__main__":
    main()
