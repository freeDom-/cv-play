from importlib.metadata import version
from pathlib import Path
import tomllib

import cvplay


def test_release_version_matches_package_metadata():
    root = Path(__file__).resolve().parents[1]
    declared = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert cvplay.__version__ == declared == version("cv-play")
