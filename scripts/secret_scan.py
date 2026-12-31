"""Automated repository security & hygiene scanner.

Verifies that ZERO IP addresses, API keys/tokens, credentials, private usernames,
or hardcoded local filesystem paths exist in any git-tracked or source file.
Used both as a pytest check and as a git pre-commit gate.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]

# Match any IPv4 address (public or private)
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b")

# Match common secrets, tokens, credentials, and hardcoded user home directories
SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("openai_or_api_sk", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("hardcoded_unix_home", re.compile(r"/home/[a-zA-Z0-9._-]+/")),
    ("hardcoded_macos_home", re.compile(r"/Users/[a-zA-Z0-9._-]+/")),
    ("hardcoded_win_home", re.compile(r"[A-Za-z]:\\Users\\[a-zA-Z0-9._-]+\\")),
    ("kaggle_api_key_json", re.compile(r'"key"\s*:\s*"[0-9a-f]{32}"')),
)

SKIP_DIRS = {
    ".git",
    "_archive",
    "data",
    "external",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "outputs",
}

TEXT_EXTENSIONS = {
    ".py", ".md", ".toml", ".json", ".yaml", ".yml", ".sh", ".txt", ".cfg", ".ini", ".example", ""
}


def _load_private_env_literals(repo_root: Path) -> list[str]:
    """Load non-generic sensitive values from local `.env` to ensure none leak into tracked code."""
    env_file = repo_root / ".env"
    if not env_file.is_file():
        return []
    sensitive_keys = {"KAGGLE_USERNAME", "REMOTE_LLM_BASE_URL", "REMOTE_LLM_API_KEY"}
    literals: list[str] = []
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k in sensitive_keys and len(v) >= 4:
            literals.append(v)
    return literals


def _candidate_files(repo_root: Path) -> list[Path]:
    """Return git-tracked files if inside a git repo, otherwise walk source tree."""
    if (repo_root / ".git").exists():
        res = subprocess.run(
            ["git", "ls-files"], cwd=repo_root, capture_output=True, text=True, check=False
        )
        if res.returncode == 0 and res.stdout.strip():
            return [repo_root / p for p in res.stdout.splitlines() if (repo_root / p).is_file()]

    files: list[Path] = []
    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = set(path.relative_to(repo_root).parts)
        if rel_parts & SKIP_DIRS:
            continue
        if path.name == ".env" or path.name.startswith(".env.") and path.name != ".env.example":
            continue
        if any(p.startswith("kernel") for p in rel_parts):
            continue
        if path.suffix in TEXT_EXTENSIONS:
            files.append(path)
    return sorted(files)


def scan_repository(repo_root: Path = REPO_ROOT) -> list[str]:
    """Scan repository files and return a list of security violation descriptions."""
    violations: list[str] = []
    env_literals = _load_private_env_literals(repo_root)

    for path in _candidate_files(repo_root):
        rel = path.relative_to(repo_root).as_posix()
        if rel == ".env":
            violations.append("CRITICAL: `.env` must NEVER be tracked by git!")
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        # Skip self-regex definitions inside secret_scan.py itself
        if rel == "scripts/secret_scan.py":
            continue

        for ip in IPV4_RE.findall(text):
            # Ignore obvious version strings like 0.0.0.0 inside docs only if none exist; block ALL IPv4!
            violations.append(f"{rel}: IPv4 address detected -> {ip}")

        for label, pattern in SENSITIVE_PATTERNS:
            for match in pattern.finditer(text):
                violations.append(f"{rel}: {label} detected -> {match.group(0)!r}")

        for literal in env_literals:
            if literal in text:
                violations.append(f"{rel}: private `.env` value leaked into tracked file!")

    return violations


def main() -> int:
    violations = scan_repository(REPO_ROOT)
    if violations:
        print("SECURITY SCAN FAILED:")
        for v in violations:
            print(f"  - {v}")
        return 1
    print("Security scan PASSED: zero IP addresses, secrets, local home paths, or `.env` leaks detected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
