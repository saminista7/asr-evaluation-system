# data preparation for fine-tuning whisper on 5k samples per language
# creates huggingface-compatible dataset from common voice and buet data
# optimized for time-bounded assessment (~90 min training)

import os
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
import random

# paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

CV_CSV = os.path.join(DATA_DIR, "common_voice", "cv-valid-train.csv")
CV_AUDIO_DIR = os.path.join(DATA_DIR, "common_voice", "cv-valid-train")

BUET_CSV = os.path.join(DATA_DIR, "buet", "train.csv")
BUET_AUDIO_DIR = os.path.join(DATA_DIR, "buet", "train_files")

OUTPUT_DIR = os.path.join(DATA_DIR, "finetune")


def load_common_voice(n_samples=50000, seed=42):
    # load english dataset from mozilla common voice
    print("loading common voice dataset...")
    df = pd.read_csv(CV_CSV)
    
    # keep only filename and text columns
    df = df[["filename", "text"]].copy()
    df.columns = ["audio_path", "text"]
    
    # make paths absolute
    df["audio_path"] = df["audio_path"].apply(
        lambda x: os.path.join(CV_AUDIO_DIR, os.path.basename(x))
    )
    
    # add language label
    df["language"] = "en"
    
    # sample n_samples
    if len(df) > n_samples:
        df = df.sample(n=n_samples, random_state=seed)
        print(f"  sampled {n_samples} english samples from {len(df)} total")
    else:
        print(f"  using all {len(df)} english samples (less than {n_samples})")
    
    return df.reset_index(drop=True)


def load_buet(n_samples=50000, seed=42):
    # load bangla dataset from buet dl sprint
    print("loading buet bangla dataset...")
    df = pd.read_csv(BUET_CSV)
    
    # keep only path and sentence columns
    df = df[["path", "sentence"]].copy()
    df.columns = ["audio_path", "text"]
    
    # make paths absolute
    df["audio_path"] = df["audio_path"].apply(
        lambda x: os.path.join(BUET_AUDIO_DIR, os.path.basename(x))
    )
    
    # add language label
    df["language"] = "bn"
    
    # sample n_samples
    if len(df) > n_samples:
        df = df.sample(n=n_samples, random_state=seed)
        print(f"  sampled {n_samples} bangla samples from {len(df)} total")
    else:
        print(f"  using all {len(df)} bangla samples (less than {n_samples})")
    
    return df.reset_index(drop=True)


def filter_valid_audio(df, check_all=False):
    # filter out rows where audio file doesn't exist
    print("checking audio file existence...")
    
    if check_all:
        # check all files - slower but thorough
        valid_mask = df["audio_path"].apply(os.path.exists)
        invalid_count = (~valid_mask).sum()
        if invalid_count > 0:
            print(f"  warning: {invalid_count} files not found, removing from dataset")
        df = df[valid_mask].reset_index(drop=True)
    else:
        # quick spot check
        sample_size = min(100, len(df))
        sample = df["audio_path"].sample(sample_size, random_state=42)
        missing = sum(1 for p in sample if not os.path.exists(p))
        if missing > 0:
            print(f"  warning: {missing}/{sample_size} sample files not found")
            print("  run with --validate_all to remove invalid entries")
        else:
            print(f"  spot check passed: {sample_size} sample files verified")
    
    return df


def split_and_save(df, train_ratio=0.9, seed=42):
    # split into train/val and save to csv
    print("splitting into train/validation sets...")
    
    train_df, val_df = train_test_split(
        df,
        test_size=(1 - train_ratio),
        random_state=seed,
        stratify=df["language"]
    )
    
    print(f"  train: {len(train_df)} samples")
    print(f"  val: {len(val_df)} samples")
    
    # count by language
    for split_name, split_df in [("train", train_df), ("val", val_df)]:
        en_count = len(split_df[split_df["language"] == "en"])
        bn_count = len(split_df[split_df["language"] == "bn"])
        print(f"    {split_name}: {en_count} english, {bn_count} bangla")
    
    # save to csv
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    train_path = os.path.join(OUTPUT_DIR, "train.csv")
    val_path = os.path.join(OUTPUT_DIR, "val.csv")
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    
    print(f"\nsaved to:")
    print(f"  {train_path}")
    print(f"  {val_path}")
    
    return train_df, val_df


def main():
    parser = argparse.ArgumentParser(description="prepare data for fine-tuning")
    parser.add_argument("--cv_samples", type=int, default=5000, help="common voice samples")
    parser.add_argument("--bn_samples", type=int, default=5000, help="bangla samples")
    parser.add_argument("--train_ratio", type=float, default=0.9, help="train split ratio")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--validate_all", action="store_true", help="check all audio files exist")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("fine-tuning data preparation")
    print("=" * 60)
    print(f"common voice samples: {args.cv_samples}")
    print(f"bangla samples: {args.bn_samples}")
    print(f"train ratio: {args.train_ratio}")
    print()
    
    # set random seed
    random.seed(args.seed)
    
    # load and sample datasets
    cv_df = load_common_voice(args.cv_samples, args.seed)
    buet_df = load_buet(args.bn_samples, args.seed)
    
    # merge
    print("\nmerging datasets...")
    combined_df = pd.concat([cv_df, buet_df], ignore_index=True)
    print(f"  total: {len(combined_df)} samples")
    
    # shuffle
    combined_df = combined_df.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    
    # validate audio files if requested
    print()
    combined_df = filter_valid_audio(combined_df, args.validate_all)
    
    # split and save
    print()
    split_and_save(combined_df, args.train_ratio, args.seed)
    
    print("\ndone!")


if __name__ == "__main__":
    main()
