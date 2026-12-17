from pathlib import Path
import joblib
import yaml
from src.data_loader import load_and_split_data


def test_data_loader():
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    X_train, X_test, y_train, y_test, _ = load_and_split_data(config)
    assert len(X_train) > 0
    assert len(X_test) > 0


def test_model_prediction():
    model_path = Path("models/knn_pipeline.joblib")
    assert model_path.exists(), "Run 'python -m src.train' first!"
    model = joblib.load(model_path)
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    _, X_test, _, _, _ = load_and_split_data(config)
    preds = model.predict(X_test.iloc[:5])
    assert len(preds) == 5