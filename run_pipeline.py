"""
pipeline/run_pipeline.py
========================
Runs the full data pipeline in sequence.

Run from ANYWHERE — it figures out its own location:
  python pipeline/run_pipeline.py       (from project root)
  python run_pipeline.py                (from inside pipeline/ folder)
"""

import subprocess
import sys
import os
from pathlib import Path

# ── Resolve project root reliably ────────────────────────────────────────────
# This file lives at:  <project_root>/pipeline/run_pipeline.py
# So project root is always one level up from this file's directory.

THIS_FILE    = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent   # <project_root>/

# Change working directory to project root so all relative paths work
os.chdir(PROJECT_ROOT)
print(f"Project root: {PROJECT_ROOT}")


def run_step(script_relative_path: str, label: str):
    """Run a pipeline script, always using its absolute path."""
    script_abs = PROJECT_ROOT / script_relative_path
    if not script_abs.exists():
        print(f"\n✗ Script not found: {script_abs}")
        print(f"  Make sure your folder structure is:")
        print(f"  rhythm/")
        print(f"  ├── app.py")
        print(f"  ├── pipeline/")
        print(f"  │   ├── run_pipeline.py        ← this file")
        print(f"  │   ├── download_data.py")
        print(f"  │   ├── clean_and_filter.py")
        print(f"  │   └── embed_and_index.py")
        sys.exit(1)

    print(f"\n{'=' * 60}")
    print(f"  STEP: {label}")
    print(f"{'=' * 60}")

    result = subprocess.run(
        [sys.executable, str(script_abs)],
        cwd=str(PROJECT_ROOT),   # always run from project root
    )

    if result.returncode != 0:
        print(f"\n✗ Step failed: {label}")
        print(f"  Fix the error above and re-run: python {script_relative_path}")
        sys.exit(1)

    print(f"\n✓ Step complete: {label}")


if __name__ == "__main__":
    print("\n🌸 RHYTHM — Full Data Pipeline")
    print("This will download ~2GB of data and may take 10–20 minutes.")
    print("Subsequent runs will skip already-downloaded files.")

    run_step("pipeline/download_data.py",    "1/3 — Download raw datasets")
    run_step("pipeline/clean_and_filter.py", "2/3 — Clean, filter & deduplicate")
    run_step("pipeline/embed_and_index.py",  "3/3 — Embed & build FAISS index")

    print("\n" + "=" * 60)
    print("✅  Pipeline complete! You can now run the app:")
    print("    streamlit run app.py")
    print("=" * 60)
