"""
make_bundle.py - packs the WHOLE project (code + real saved results) into one zip.

Use in Colab after the notebook has run sections 6-9:
    1. upload the project zip, unzip it, cd into the project folder (the one that contains this file)
    2. !python make_bundle.py --results /content/<folder where the notebook saved data/ and models/>
       (leave out --results if the notebook saved them in the current folder)
    3. download  Smart-Retail-FINAL.zip  and unzip it on your PC -> python -m streamlit run app.py
"""
import argparse, os, shutil, sys, zipfile
from pathlib import Path

CODE = Path(__file__).resolve().parent
REQUIRED = {  # file -> notebook cell that creates it
    "data/processed/customer_segments.csv": "7 (save_segmentation)", "data/processed/cluster_profile.csv": "7 (save_segmentation)",
    "data/processed/cluster_names.csv": "7.8", "data/processed/kmeans_evaluation.csv": "7 (save_segmentation)",
    "data/processed/method_comparison.csv": "7 (save_segmentation)", "data/processed/product_summary.csv": "9.1",
    "data/processed/recommender_rules.csv": "9.3", "data/processed/basket_items.csv": "8.6",
    "data/processed/basket_matrix.npz": "8.6", "data/processed/algorithm_comparison.csv": "8.6",
    "data/processed/customer_features.csv": "6", "data/processed/eda/summary.json": "5 (save EDA tables)",
    "models/kmeans_rfm.joblib": "7", "models/preprocessor_rfm.joblib": "6", "models/rfm_config.json": "6 / 7",
}
SKIP_DIRS = {".venv", "venv", "__pycache__", ".git", ".ipynb_checkpoints"}
SKIP_FILES = {"cleaned_transactions.parquet"}          # big, not needed by the app
SKIP_EXT = {".xlsx", ".xls", ".zip"}                   # raw dataset / old archives


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=".", help="folder that contains data/processed and models")
    ap.add_argument("--out", default="Smart-Retail-FINAL.zip")
    a = ap.parse_args()
    res = Path(a.results).resolve()
    missing = [(f, c) for f, c in REQUIRED.items() if not (res / f).exists()]
    for f in ("app.py", "src/eda.py", "requirements.txt"):
        if not (CODE / f).exists():
            missing.append((f, "code folder: upload the project zip"))
    if missing:
        print("STILL MISSING (the app will not fully work):")
        for f, c in missing:
            print(f"  - {f}   <- notebook cell {c}")
    else:
        print("All required files found.")
    out = Path(a.out).resolve()
    n = 0
    seen = set()
    def ok(p):
        return not (p.is_dir() or any(part in SKIP_DIRS for part in p.parts) or p.name in SKIP_FILES
                    or p.suffix in SKIP_EXT or p.resolve() == out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        # 1) code: everything in the project folder, but data/ and models/ come from the results folder
        sources = [(CODE, lambda rel: rel.parts[0] not in ("data", "models") or res == CODE)]
        if res != CODE:
            sources.append((res, lambda rel: rel.parts[0] in ("data", "models")))
        for base, keep in sources:
            for p in base.rglob("*"):
                rel = p.relative_to(base)
                if ok(p) and keep(rel) and str(rel) not in seen:
                    seen.add(str(rel))
                    z.write(p, Path("Smart-Retail-Customer-Intelligence") / rel); n += 1
    print(f"Wrote {out} ({n} files, {out.stat().st_size / 1e6:.1f} MB)")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
