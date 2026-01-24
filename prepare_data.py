# simple data preparation script for bilingual asr by ahanf
# loads both datasets and merges them into train/val/test splits

import os
import pandas as pd
from sklearn.model_selection import train_test_split

# paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

CV_CSV = os.path.join(DATA_DIR, "common_voice", "cv-valid-train.csv")
CV_AUDIO_DIR = os.path.join(DATA_DIR, "common_voice", "cv-valid-train")

BUET_CSV = os.path.join(DATA_DIR, "buet", "train.csv")
BUET_AUDIO_DIR = os.path.join(DATA_DIR, "buet", "train_files")


def load_common_voice():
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
    
    print(f"  loaded {len(df)} english samples")
    return df


def load_buet():
    # load bangla dataset from buet dl sprint
    print("loading buet dataset...")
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
    
    print(f"  loaded {len(df)} bangla samples")
    return df


def check_audio_exists(df, sample_size=100):
    # quick check if audio files actually exist
    # only checks a sample to save time
    print("checking if sample audio files exist...")
    sample = df.sample(min(sample_size, len(df)), random_state=42)
    
    missing = 0
    for path in sample["audio_path"]:
        if not os.path.exists(path):
            missing += 1
    
    if missing > 0:
        print(f"  warning: {missing}/{len(sample)} sample files not found")
    else:
        print(f"  all {len(sample)} sample files exist")
    
    return missing == 0


def split_data(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    # split into train/val/test with stratification by language
    print("splitting data into train/val/test...")
    
    # first split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df, 
        test_size=(val_ratio + test_ratio),
        random_state=42,
        stratify=df["language"]
    )
    
    # second split: val vs test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_ratio / (val_ratio + test_ratio),
        random_state=42,
        stratify=temp_df["language"]
    )
    
    print(f"  train: {len(train_df)} samples")
    print(f"  val: {len(val_df)} samples")
    print(f"  test: {len(test_df)} samples")
    
    return train_df, val_df, test_df


def main():
    print("=" * 50)
    print("bilingual asr data preparation")
    print("=" * 50)
    
    # load both datasets
    cv_df = load_common_voice()
    buet_df = load_buet()
    
    # merge them
    print("\nmerging datasets...")
    combined_df = pd.concat([cv_df, buet_df], ignore_index=True)
    print(f"  total: {len(combined_df)} samples")
    print(f"  english: {len(combined_df[combined_df['language'] == 'en'])}")
    print(f"  bangla: {len(combined_df[combined_df['language'] == 'bn'])}")
    
    # check if audio files exist
    print()
    check_audio_exists(combined_df)
    
    # split the data
    print()
    train_df, val_df, test_df = split_data(combined_df)
    
    # save to csv files
    print("\nsaving split files...")
    output_dir = os.path.join(DATA_DIR, "processed")
    os.makedirs(output_dir, exist_ok=True)
    
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    
    print(f"  saved to {output_dir}/")
    print("\ndone!")


if __name__ == "__main__":
    main()
