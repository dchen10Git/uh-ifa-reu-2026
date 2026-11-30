"""Copy sim files from a source folder to sim_results, but only the sim_ids
listed in sim_ids_to_run.txt (one id per line).

Usage:
    python sync_sims.py              # do the copy
    python sync_sims.py --dry-run    # show what would be copied
    python sync_sims.py --dest <dir> # override destination folder
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SRC = Path("/Volumes/Astrophotos/dataset2pl_AdaptiveDrag")
DEST = BASE_DIR.parent / "sim_results" / "dataset2pl_AdaptiveDrag"
IDS_FILE = BASE_DIR / "sim_ids_to_run.txt"


def read_ids(path):
    ids = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.append(int(line))
    return sorted(set(ids))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dest", type=Path, default=DEST)
    args = parser.parse_args()

    if not SRC.is_dir():
        sys.exit(f"Source not found (is the drive mounted?): {SRC}")
    args.dest.mkdir(parents=True, exist_ok=True)

    names, missing = [], []
    for sim_id in read_ids(IDS_FILE):
        name = f"sim{sim_id}.h5"
        (names if (SRC / name).exists() else missing).append(name)

    print(f"{len(names)} files to copy, {len(missing)} not found in source")
    if missing:
        print("Missing:", ", ".join(missing))
    if not names:
        return

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(names) + "\n")
        list_file = f.name

    cmd = ["rsync", "-av", "--progress", f"--files-from={list_file}", f"{SRC}/", f"{args.dest}/"]
    if args.dry_run:
        cmd.insert(1, "--dry-run")
    subprocess.run(cmd, check=True)
    Path(list_file).unlink()


if __name__ == "__main__":
    main()
