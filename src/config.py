from pathlib import Path

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"


def load_config(path: Path = _DEFAULT_CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    vector_store_path = config.get("vector_store", {}).get("path", "./faiss_index")
    if not Path(vector_store_path).is_absolute():
        config["vector_store"]["path"] = str(_PROJECT_ROOT / vector_store_path)
    return config
