import json
import numpy as np
from pathlib import Path

def save_calibration(path: Path, H: np.ndarray, meta: dict=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "H": H.tolist(),
        "metadata": meta or {}
    }
    path.write_text(json.dumps(data, indent=2))

def load_calibration(path: Path):
    data = json.loads(Path(path).read_text())
    H = np.array(data["H"])
    meta = data.get("metadata", {})
    return H, meta