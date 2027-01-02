"""Parameterized Kaggle CPU Notebook Builder (reads all private IDs from `.env`).

Generates self-contained, internet-off, CPU-only (`enable_gpu: false`) Kaggle
submission notebooks directly from `src/novartis_pfs/` for any supported variant:
  - `v24a`: Exact V17 0.72 anchor + Clean Clinical Trio (Public LB 0.72, Rank #826)
  - `v24b`: 5-Paradigm Grandmaster V23 + Clean Clinical Trio (0.6680 Untouched Lock-Box)
  - `v23`:  5-Paradigm Grandmaster V23 (Cox-GP MS6 + TabM + TabM-DeepHit + RK + Int2)
  - `v17`:  Exact 0.72 PublicBlend backbone + schedule-invariant companions

Usage:
    python scripts/build_kaggle_kernel.py --variant v24a
    python scripts/build_kaggle_kernel.py --variant v24b --out-dir kernel_v24b
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from novartis_pfs.config import Settings  # noqa: E402

PKG_ROOT = REPO_ROOT / "src" / "novartis_pfs"

COMMON_MODULES: tuple[str, ...] = (
    "data.py",
    "features/clinical_panels.py",
    "features/landmark_views.py",
    "models/primitives.py",
    "models/recency_and_hazard.py",
    "models/pairwise_rankers.py",
    "models/probit_rankers.py",
    "models/temporal_companions.py",
    "models/domain_blocks.py",
    "models/anchor_ensemble.py",
)

V23_EXTRA_MODULES: tuple[str, ...] = (
    "models/coxgp_kernel.py",
    "models/multiparadigm_v22.py",
    "models/deep_survival.py",
)

V24_EXTRA_MODULES: tuple[str, ...] = (
    "features/clinical_trio.py",
    "models/ipcw_rkhs.py",
    "models/clinical_trio_ensembles.py",
)


def _strip_internal_imports(path: Path) -> str:
    """Strip intra-package `novartis_pfs` imports when inlining cells into one notebook."""
    lines = path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    in_paren = False
    for line in lines:
        if in_paren:
            if ")" in line:
                in_paren = False
            continue
        if line.startswith(("from novartis_pfs", "import novartis_pfs")):
            if "(" in line and ")" not in line:
                in_paren = True
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def _embed_tabm_cell(tabm_dir: Path | None) -> str:
    """Inline pure-Python Apache-2.0 `tabm` and `rtdl_num_embeddings` modules via zlib+base64."""
    if tabm_dir is None or not tabm_dir.is_dir():
        raise FileNotFoundError(
            "Offline TabM modules not found. Place `tabm.py` and `rtdl_num_embeddings.py` "
            "under `EXTERNAL_DIR/tabm_offline/` (configured in `.env`)."
        )
    blobs: dict[str, str] = {}
    for fname in ("rtdl_num_embeddings.py", "tabm.py"):
        raw = (tabm_dir / fname).read_bytes()
        blobs[fname] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    return (
        "import base64, sys, tempfile, zlib\n"
        "from pathlib import Path\n"
        "_TABM_DIR = Path(tempfile.mkdtemp(prefix='tabm_offline_'))\n"
        f"_TABM_BLOBS = {json.dumps(blobs)}\n"
        "for _fn, _b64 in _TABM_BLOBS.items():\n"
        "    (_TABM_DIR / _fn).write_bytes(zlib.decompress(base64.b64decode(_b64)))\n"
        "if str(_TABM_DIR) not in sys.path:\n"
        "    sys.path.insert(0, str(_TABM_DIR))\n"
    )


SETUP_CELL = '''import glob, os, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
os.environ.update(HF_HUB_OFFLINE="1", TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")

import numpy as np
import pandas as pd
import torch
torch.set_num_threads(min(os.cpu_count() or 4, 4))

ROOT_IN = os.environ.get("INPUT_ROOT", "/kaggle/input")
spfn_hits = sorted(glob.glob(ROOT_IN + "/**/survivalpfn_v0.1.pt", recursive=True))
SPFN_CKPT = spfn_hits[0] if spfn_hits else None
SPFN_PKG = None
if SPFN_CKPT:
    est_hits = sorted(glob.glob(ROOT_IN + "/**/survival_estimator.py", recursive=True))
    SPFN_PKG = str(Path(est_hits[0]).parent.parent) if est_hits else None
'''


def _build_run_cell(variant: str, competition: str) -> str:
    common_init = (
        "spfn_ckpt=SPFN_CKPT, spfn_pkg_dir=SPFN_PKG, "
        "trio_seeds=(512, 539, 584, 617, 701), "
        "nthread=min(os.cpu_count() or 4, 4), spfn_device='cpu', "
        "probit_repeats=10, hazard_repeats=5, use_capped_ft=True, blend_w=(0.68, 0.20, 0.12)"
    )
    if variant == "v17":
        ctor = f"V17Ensemble({common_init})"
    elif variant == "v23":
        ctor = f"V23Ensemble(tabm_device='cpu', {common_init})"
    elif variant == "v24a":
        ctor = f"V24aEnsemble(a_late=0.25, a_old=0.40, w_cm=0.08, cm_l2=30.0, {common_init})"
    elif variant == "v24a-strong":
        ctor = f"V24aEnsemble(a_late=0.30, a_old=0.45, w_cm=0.10, cm_l2=30.0, {common_init})"
    elif variant == "v24dh":
        ctor = f"V24dhEnsemble(w_dh=0.15, a_late=0.25, a_old=0.40, w_cm=0.08, cm_l2=30.0, tabm_device='cpu', {common_init})"
    elif variant == "v24b":
        ctor = f"V24bEnsemble(a_late=0.25, a_old=0.40, w_cm=0.08, cm_l2=30.0, tabm_device='cpu', {common_init})"
    elif variant == "v25-split":
        ctor = f"V25SplitEnsemble(w_ipcw_trial=0.0, reg_v17_w=0.20, use_synth_e=True, tabm_device='cpu', {common_init})"
    elif variant == "v25-ipcw-split":
        ctor = f"V25SplitEnsemble(w_ipcw_trial=0.30, reg_v17_w=0.20, use_synth_e=True, tabm_device='cpu', {common_init})"
    elif variant == "v25-pure-ipcw":
        ctor = (
            f"V25PureIPCWEnsemble(w_ipcw=0.20, a_late=0.20, a_drop=0.10, a_w2drop=0.08, "
            f"a_old=0.55, w_cm=0.10, cm_l2=30.0, {common_init})"
        )
    elif variant == "v26a":
        ctor = (
            f"V26ClinicalEnsemble(a_late=0.25, a_drop=0.20, a_w2drop=0.16, a_old=0.60, "
            f"w_cm=0.10, w_lit=0.08, cm_l2=30.0, {common_init})"
        )
    elif variant == "v26b":
        ctor = (
            f"V26ClinicalEnsemble(a_late=0.20, a_drop=0.10, a_w2drop=0.08, a_old=0.55, "
            f"w_cm=0.10, w_lit=0.08, cm_l2=30.0, {common_init})"
        )
    else:
        raise ValueError(f"Unsupported variant: {variant}")

    return f'''t0 = time.time()
print(f"Python {{sys.version.split()[0]}} | torch {{torch.__version__}} | SPFN={{SPFN_CKPT is not None}}", flush=True)
hits = sorted(glob.glob(ROOT_IN + "/**/{competition}/train.csv", recursive=True))
if not hits:
    hits = sorted(glob.glob(ROOT_IN + "/**/train.csv", recursive=True))
assert len(hits) >= 1, f"train.csv not found under {{ROOT_IN}}"
root = Path(hits[0]).parent
tr, ttabs = load_split(root, "train")
te, etabs = load_split(root, "test")

ens = {ctor}.fit(tr, ttabs)
print(f"[{variant}] Fit complete in {{time.time() - t0:.1f}}s", flush=True)

pred = ens.predict(te, etabs)
assert len(pred) == len(te) and np.isfinite(pred).all(), "Non-finite predictions!"

sub = pd.DataFrame({{"USUBJID": te.USUBJID.values, "prediction": pred}})
sample = pd.read_csv(root / "sample_submission.csv")
assert set(sub.USUBJID) == set(sample.USUBJID) and sub.USUBJID.is_unique
sub = sub.set_index("USUBJID").reindex(sample.USUBJID).reset_index()
assert np.isfinite(sub.prediction).all() and len(sub) == len(sample)
sub.to_csv("submission.csv", index=False)
print(f"[{variant}] OK in {{time.time() - t0:.1f}}s | n_tr={{len(tr)}} n_te={{len(te)}}", flush=True)
'''


def build_kernel(variant: str, out_dir: Path, settings: Settings) -> Path:
    """Assemble notebook `.ipynb` and `kernel-metadata.json` for `variant`."""
    if not settings.kaggle_username:
        raise ValueError("KAGGLE_USERNAME is not set. Copy `.env.example` to `.env` and set KAGGLE_USERNAME.")

    modules: list[str] = list(COMMON_MODULES)
    cells: list[str] = [SETUP_CELL]

    if variant in ("v23", "v24b", "v24dh", "v25-split", "v25-ipcw-split"):
        cells.append(_embed_tabm_cell(settings.tabm_offline_dir))
        modules.extend(V23_EXTRA_MODULES)
    elif variant == "v25-pure-ipcw":
        modules.append("models/coxgp_kernel.py")
    if variant in ("v24a", "v24a-strong", "v24b", "v24dh", "v25-split", "v25-ipcw-split", "v25-pure-ipcw", "v26a", "v26b"):
        modules.extend(V24_EXTRA_MODULES)

    for rel in modules:
        if rel == "models/ipcw_rkhs.py" and variant in ("v24a", "v24a-strong", "v26a", "v26b"):
            continue
        src = _strip_internal_imports(PKG_ROOT / rel)
        if rel == "models/clinical_trio_ensembles.py" and variant in ("v24a", "v24a-strong", "v25-pure-ipcw", "v26a", "v26b"):
            src = src.split("\nclass V24bEnsemble", 1)[0] + "\n"
        cells.append(src)
    cells.append(_build_run_cell(variant, settings.kaggle_competition))

    nb = {
        "cells": [
            {
                "cell_type": "code",
                "id": f"c{i}",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": src.splitlines(True),
            }
            for i, src in enumerate(cells)
        ],
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = f"novartis-pfs-{variant}"
    nb_path = out_dir / f"{slug}.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta = {
        "id": f"{settings.kaggle_username}/{slug}",
        "title": f"Novartis PFS {variant}",
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [settings.kaggle_spfn_dataset],
        "kernel_sources": [],
        "model_sources": [],
        "competition_sources": [settings.kaggle_competition],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return nb_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CPU-only Kaggle kernel from novartis_pfs.")
    parser.add_argument(
        "--variant",
        choices=("v17", "v23", "v24a", "v24a-strong", "v24dh", "v24b", "v25-split", "v25-ipcw-split", "v25-pure-ipcw", "v26a", "v26b"),
        default="v26a",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    settings = Settings.from_env()
    out_dir = args.out_dir if args.out_dir is not None else (REPO_ROOT / f"kernel_{args.variant}")
    nb_path = build_kernel(args.variant, out_dir, settings)
    print(f"Built {nb_path} (CPU-only, internet=False, user from .env).")


if __name__ == "__main__":
    main()
