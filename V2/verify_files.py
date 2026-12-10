"""Check SHA-256 for V2 and its five parent-project inference weights.

Run from any directory: python3 V2/verify_files.py
From the project root, sha256sum --quiet -c V2/SHA256SUMS is equivalent.
Before delivery use --freeze once to create the manifest. Keep an existing
manifest as evidence; a changed release needs its own snapshot.
"""
import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = HERE / "SHA256SUMS"

# Digests from the V1 runtime records, the RE10K/VAE training report and the
# frozen motion-1000 selection. These files are referenced, not copied into V2.
PARENT = {
    "Depth Pro 2/models/DepthPro2-S/model.safetensors": "583c4d630779fd231f969c738733624963ad34bd3c29f9c64088257e3436f97c",
    "weights/miniworld/MiniWorld_0_5b_re10k.pt": "184c135964a212907de77a4a00e6a9e7ca6bae0eb74377ee8cd68dfca0e3fc9d",
    "weights/miniworld/Wan2.2_VAE.pth": "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36",
    "V1/weights/driver/last.pt": "e4283a602ef9973c9c48c7450a96a1c5a65e9e1836e2c82ca352377e52d1d22b",
    "runs/miniworld-motion-20261207/training/checkpoint-1000.pt": "e863410ef4fb9f4fa6221dc054a00f5b73ecd83e208456bb3f66558e850fc780",
}


def digest(filename):
    with filename.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(entries):
    errors = []
    for name, expected in sorted(entries.items()):
        path = ROOT / name
        try:
            if not path.resolve().is_relative_to(ROOT) or digest(path) != expected:
                errors.append(name)
        except OSError as error:
            errors.append(f"{name}: {error}")
    if errors:
        raise SystemExit("SHA-256 check failed:\n" + "\n".join(errors))
    print(f"Verified SHA-256 for {len(entries)} files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true", help="Create V2/SHA256SUMS (refuses overwrite)")
    mode.add_argument("--external-only", action="store_true", help="Check all five external model files")
    args = parser.parse_args()
    if args.external_only:
        verify(PARENT)
    elif args.freeze:
        if MANIFEST.exists():
            raise SystemExit("Existing SHA256SUMS preserved")
        verify(PARENT)
        entries = dict(PARENT)
        for path in sorted(HERE.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix in (".pyc", ".tmp"):
                continue
            if path.is_symlink():
                raise SystemExit(f"Index external files by name instead of symlink: {path}")
            name = str(path.relative_to(ROOT))
            entries[name] = digest(path)
        body = "".join(f"{sha}  {name}\n" for name, sha in sorted(entries.items()))
        with MANIFEST.open("x") as f:
            f.write(body)
        print(f"Wrote {len(entries)} entries to {MANIFEST}")
    else:
        entries = {}
        for line in MANIFEST.read_text().splitlines():
            sha, name = line.split("  ", 1)
            p = Path(name)
            if p.is_absolute() or ".." in p.parts or name in entries:
                raise SystemExit(f"Unexpected manifest path: {name}")
            entries[name] = sha
        if any(entries.get(name) != sha for name, sha in PARENT.items()):
            raise SystemExit("External weight identity differs from the pinned inference recipe")
        verify(entries)


if __name__ == "__main__":
    main()
