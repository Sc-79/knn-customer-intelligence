import shutil
from pathlib import Path
import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split


def download_from_kaggle(dataset_handle: str, file_name: str, raw_dir: str) -> Path:
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    destination = raw_path / file_name

    # আগে ডাউনলোড করা থাকলে আবার ডাউনলোড করবে না
    if destination.exists():
        print(f"Dataset already exists: {destination}")
        return destination

    print(f"Downloading {dataset_handle} from Kaggle...")
    cached_path = Path(kagglehub.dataset_download(dataset_handle))
    source_file = cached_path / file_name

    if not source_file.exists():
        raise FileNotFoundError(f"{file_name} not found in {cached_path}")

    shutil.copy(source_file, destination)
    print(f"Saved dataset to {destination}")
    return destination


def load_and_split_data(config: dict):
    data_cfg = config["data"]
    csv_path = download_from_kaggle(
        dataset_handle=data_cfg["kaggle_dataset"],
        file_name=data_cfg["file_name"],
        raw_dir=data_cfg["raw_dir"],
    )

    df = pd.read_csv(csv_path)

    # অপ্রয়োজনীয় কলাম বাদ দেওয়া ও মিসিং ভ্যালু ক্লিন করা
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df = df.dropna()

    target = data_cfg["target_column"]
    y = df[target].map({"Yes": 1, "No": 0}) if df[target].dtype == "object" else df[target]
    X = pd.get_dummies(df.drop(columns=[target]), drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, ["No", "Yes"]