"""MLflow helpers: local SQLite store + local artifact folder, one experiment `citrus-seasonal`.

No tracking server is needed: ``mlflow ui --backend-store-uri sqlite:///<mlflow_dir>/mlflow.db`` opens the UI.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
import pandas as pd

EXPERIMENT = "citrus-seasonal"
MODEL_NAME = "citrus-harvest"


def setup(mlflow_dir: Path) -> None:
    """Point MLflow at a local SQLite database and artifact folder (created if missing)."""
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(mlflow_dir / 'mlflow.db').resolve().as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(mlflow_dir / "artifacts").resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)


class ForecasterPyfunc(mlflow.pyfunc.PythonModel):
    """Wraps the pickled Forecaster (including baseline B1) so the registry holds a reloadable bundle.

    Input: the feature frame produced by ``citrus.features.build_features``. Output: kg per unit.
    """

    def load_context(self, context):
        import joblib

        self.fc = joblib.load(Path(context.artifacts["bundle"]) / "forecaster.joblib")

    def predict(self, context, model_input: pd.DataFrame, params=None):
        return self.fc.predict(model_input)["pred_kg"].to_numpy()
