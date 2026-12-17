import logging
from pathlib import Path
import joblib
import yaml
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.data_loader import load_and_split_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def train():
    config = yaml.safe_load(Path("configs/config.yaml").read_text())

    # ১. ডেটা লোড
    X_train, X_test, y_train, y_test, target_names = load_and_split_data(config)

    # ২. পাইপলাইন তৈরি (Scaling + KNN)
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ])

    # ৩. সেরা K, Weight ও Distance Metric খোঁজা
    param_grid = {
        "knn__n_neighbors": config["model"]["n_neighbors"],
        "knn__weights": config["model"]["weights"],
        "knn__metric": config["model"]["metrics"],
    }

    logging.info("Training KNN with GridSearchCV...")
    grid = GridSearchCV(
        pipeline,
        param_grid,
        cv=config["model"]["cv_folds"],
        scoring="f1",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)

    logging.info(f"Best Params: {grid.best_params_}")
    logging.info(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=target_names))

    # ৪. মডেল সেভ করা
    save_path = Path(config["model"]["save_path"])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, save_path)
    logging.info(f"Model saved to {save_path}")


if __name__ == "__main__":
    train()