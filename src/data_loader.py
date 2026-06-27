import os
import pandas as pd
from src.utils import (
    setup_logging,
    get_data_path,
    get_processed_path,
    ensure_dirs,
    PROJECT_ROOT,
)

logger = setup_logging("data_loader")


def download_dataset() -> str:
    try:
        import kagglehub

        logger.info("Downloading dataset via kagglehub...")
        path = kagglehub.dataset_download("lainguyn123/student-performance-factors")
        files = os.listdir(path)
        csv_file = [f for f in files if f.endswith(".csv")][0]
        src = os.path.join(path, csv_file)
        dst = os.path.join(PROJECT_ROOT, "data", "raw", csv_file)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            import shutil
            shutil.copy2(src, dst)
            logger.info(f"Dataset copied to {dst}")
        else:
            logger.info(f"Dataset already exists at {dst}")
        return dst
    except ImportError:
        logger.warning("kagglehub not installed. Place the CSV manually in data/raw/.")
        return get_data_path()
    except Exception as e:
        logger.warning(f"kagglehub download failed: {e}. Use manual download instead.")
        return get_data_path()


def load_data(filepath: str | None = None) -> pd.DataFrame:
    ensure_dirs()
    if filepath is None:
        filepath = get_data_path()
        if not os.path.exists(filepath):
            filepath = download_dataset()
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at {filepath}. "
            "Run 'python src/data_loader.py' to download, "
            "or manually place StudentPerformanceFactors.csv in data/raw/"
        )
    df = pd.read_csv(filepath)
    logger.info(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def save_processed(df: pd.DataFrame) -> str:
    path = get_processed_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    logger.info(f"Processed data saved to {path}")
    return path


if __name__ == "__main__":
    download_dataset()
