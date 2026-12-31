"""Automated security and configuration tests: guarantees ZERO IPs, secrets, or `.env` leaks."""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from novartis_pfs.config import Settings  # noqa: E402
from secret_scan import scan_repository  # noqa: E402


def test_zero_secrets_or_ip_addresses_in_repo():
    violations = scan_repository(REPO_ROOT)
    assert violations == [], f"Security scan violations found:\n" + "\n".join(violations)


def test_settings_loads_from_custom_env_file(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "KAGGLE_USERNAME=example_user\n"
        "KAGGLE_COMPETITION=custom-comp\n"
        "DATA_DIR=custom_data\n"
        "N_THREADS=6\n",
        encoding="utf-8",
    )
    for k in ("KAGGLE_USERNAME", "KAGGLE_COMPETITION", "DATA_DIR", "N_THREADS"):
        monkeypatch.delenv(k, raising=False)

    s = Settings.from_env(env_path=env_file)
    assert s.kaggle_username == "example_user"
    assert s.kaggle_competition == "custom-comp"
    assert s.data_dir.name == "custom_data"
    assert s.n_threads == 6


def test_gitignore_protects_env_data_and_weights():
    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for required in (".env", "data/", "external/", "_archive/", "kernel_*/"):
        assert required in gi, f"Missing critical .gitignore entry: {required}"
