"""Build the five inputs for notebook 14 from the original dataset."""

from pathlib import Path
import os
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
# Отдельный процесс освобождает память после каждого этапа.
STAGES = {
    "splits": ["prepare", "catalog_stats", "validation", "finalize"],
    "candidates": [
        "baseline_stats",
        "baseline_index",
        "baselines",
        "priority_fusion",
        "recall_index",
        "recall_sources",
        "recall_eval",
        "graph_sources",
        "graph_eval",
        "temporal_sources",
        "stage_b",
    ],
    "fusion": [
        "intent_features",
        "intent_train",
        "activity_stats",
        "activity_train",
        "pool_eval",
        "stage_c",
        "audit_bc",
    ],
    "features": ["d_index", "d_history", "stage_d", "audit_d"],
}


def main():
    for name in ("history.parquet", "catalog.parquet", "requests_extra.parquet"):
        if not (ROOT / "data" / name).is_file():
            raise FileNotFoundError(ROOT / "data" / name)
    env = os.environ.copy()
    env.setdefault("POLARS_MAX_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "2")
    for stage, scripts in STAGES.items():
        for script in scripts:
            print(f"[{stage}] {script}", flush=True)
            subprocess.run(
                [sys.executable, "-u", f"training/{script}.py"], cwd=ROOT, env=env, check=True
            )
    folder = ROOT / "artifacts" / "stage_d"
    files = [folder / f"features_{d}.parquet" for d in (4, 3, 2)]
    files += [folder / "schema.json", ROOT / "training/kit/y2.parquet"]
    dest = ROOT / "artifacts/catboost_data.zip"
    with zipfile.ZipFile(dest.with_suffix(".tmp"), "w") as archive:
        for path in files:
            archive.write(path, path.name)
    dest.with_suffix(".tmp").replace(dest)
    print(dest)


if __name__ == "__main__":
    main()
