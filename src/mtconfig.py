"""Configuration handling for the MetaTerrain HCC reproduction package.

Every input location is supplied by the user in a YAML file.  No absolute path,
credential or patient identifier is stored in this repository.  The default
configuration file is ``config/paths.yaml`` (copy ``config/paths.example.yaml``);
the environment variable ``METATERRAIN_CONFIG`` overrides it.

The loader only resolves paths and reads the sample manifest.  It performs no
network access and writes nothing.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

_DEFAULT = "config/paths.yaml"


class Config:
    """Resolved configuration.

    Attributes
    ----------
    work : Path
        Directory that receives every generated table, cache array and figure.
    inputs : dict[str, Path]
        Named input files/directories.  Accessible as attributes.
    params : dict
        Numeric or string options that are not paths.
    """

    def __init__(self, data: dict, config_path: Path):
        self.config_path = config_path
        self._base = config_path.parent
        self.work = self._resolve(data.get("work_dir", "work"))
        self.inputs = {
            key: self._resolve(value)
            for key, value in (data.get("inputs") or {}).items()
        }
        self.params = dict(data.get("params") or {})

    def _resolve(self, value) -> Path:
        text = os.path.expandvars(os.path.expanduser(str(value)))
        path = Path(text)
        return path if path.is_absolute() else (self._base / path).resolve()

    def __getattr__(self, name):
        # Only called when normal attribute lookup fails.
        inputs = self.__dict__.get("inputs", {})
        if name in inputs:
            return inputs[name]
        raise AttributeError(
            f"configuration key '{name}' is not defined; "
            f"add it under 'inputs' in {self.__dict__.get('config_path')}"
        )

    def require(self, *keys: str) -> None:
        """Raise a single readable error listing every missing input."""
        missing = [f"{k} -> {self.inputs[k]}" for k in keys if not self.inputs[k].exists()]
        if missing:
            raise FileNotFoundError(
                "missing configured input(s):\n  " + "\n  ".join(missing)
            )

    def xenium_samples(self) -> list[dict]:
        """Read the private-section manifest.

        Required columns: ``sample_key``, ``display_label``, ``h5ad``.
        Optional column: ``group``.  Relative ``h5ad`` paths are resolved
        against the manifest's own directory.  The manifest is not part of
        this repository.
        """
        import pandas as pd

        path = self.inputs["xenium_manifest"]
        table = pd.read_csv(path, sep="\t", dtype=str)
        needed = {"sample_key", "display_label", "h5ad"}
        if not needed <= set(table.columns):
            raise ValueError(f"{path} must contain columns {sorted(needed)}")
        records = []
        for row in table.to_dict("records"):
            h5ad = Path(row["h5ad"])
            if not h5ad.is_absolute():
                h5ad = (path.parent / h5ad).resolve()
            records.append(
                {
                    "sample_key": str(row["sample_key"]),
                    "display_label": str(row["display_label"]),
                    "group": str(row.get("group") or ""),
                    "h5ad": h5ad,
                }
            )
        keys = [r["sample_key"] for r in records]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate sample_key in the Xenium manifest")
        return records


def load(path: str | None = None) -> Config:
    """Load and resolve a configuration file."""
    chosen = path or os.environ.get("METATERRAIN_CONFIG", _DEFAULT)
    config_path = Path(chosen).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(
            f"configuration file not found: {config_path}\n"
            "Copy config/paths.example.yaml to config/paths.yaml and edit the paths."
        )
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return Config(data, config_path.resolve())
