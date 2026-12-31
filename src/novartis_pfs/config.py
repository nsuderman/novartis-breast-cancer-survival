"""Environment-backed runtime configuration for Novartis PFS Survival.

Loads configuration strictly from `.env` (gitignored) and process environment
variables so that no usernames, local filesystem paths, credentials, or
network endpoints are ever hardcoded in source control.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


def _parse_dotenv(env_path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE `.env` file without requiring third-party packages."""
    parsed: dict[str, str] = {}
    if not env_path.is_file():
        return parsed
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            parsed[key] = value
    return parsed


def load_env(env_path: Path | None = None) -> dict[str, str]:
    """Load `.env` variables into `os.environ` (without overwriting existing env vars)."""
    root = Path(__file__).resolve().parents[2]
    target = env_path if env_path is not None else root / ".env"
    values = _parse_dotenv(target)
    for k, v in values.items():
        os.environ.setdefault(k, v)
    return values


@dataclass(frozen=True)
class Settings:
    """Typed project configuration loaded from environment variables."""

    repo_root: Path
    data_dir: Path
    external_dir: Path
    output_dir: Path
    kaggle_username: str
    kaggle_competition: str
    kaggle_spfn_dataset: str
    cuda_visible_devices: str
    n_threads: int

    @classmethod
    def from_env(cls, env_path: Path | None = None) -> "Settings":
        """Build `Settings` from `.env` + environment variables."""
        root = Path(__file__).resolve().parents[2]
        load_env(env_path)

        def _resolve(var: str, default: str) -> Path:
            p = Path(os.environ.get(var, default))
            return p if p.is_absolute() else (root / p)

        return cls(
            repo_root=root,
            data_dir=_resolve("DATA_DIR", "data"),
            external_dir=_resolve("EXTERNAL_DIR", "external"),
            output_dir=_resolve("OUTPUT_DIR", "outputs"),
            kaggle_username=os.environ.get("KAGGLE_USERNAME", "").strip(),
            kaggle_competition=os.environ.get("KAGGLE_COMPETITION", "novartis-breastcancer").strip(),
            kaggle_spfn_dataset=os.environ.get(
                "KAGGLE_SPFN_DATASET", "leoprovorov/survivalpfn-v01-offline"
            ).strip(),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", "").strip(),
            n_threads=max(1, int(os.environ.get("N_THREADS", "4"))),
        )

    @property
    def spfn_checkpoint(self) -> Path | None:
        """Return path to offline SurvivalPFN checkpoint if present locally."""
        p = self.external_dir / "survivalpfn" / "survivalpfn_v0.1.pt"
        return p if p.is_file() else None

    @property
    def spfn_package_dir(self) -> Path | None:
        """Return path to offline SurvivalPFN inference package if present locally."""
        p = self.external_dir / "survivalpfn" / "survivalpfn-inference"
        return p if p.is_dir() else None

    @property
    def tabm_offline_dir(self) -> Path | None:
        """Return path to offline TabM package directory if present locally."""
        p = self.external_dir / "tabm_offline"
        return p if p.is_dir() else None
