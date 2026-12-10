"""Materialize V1 inference files into a NEW directory for mounting as /work.

Requires Python 3.11+ and Git. Does not launch a model or access the network.
Mount V1/data/hub separately at /cache. Supply the matching environment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

archive = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('new_directory', type=Path)
    args = parser.parse_args()
    dest = args.new_directory.resolve()
    if dest.is_relative_to(archive):
        parser.error('Choose a new directory outside the archive')
    dest.mkdir(parents=True, exist_ok=False)
    upstream = dest / 'source/MiniWorld'
    upstream.parent.mkdir()
    subprocess.run(['git', 'clone', '--quiet', str(archive / 'configs/MiniWorld.bundle'), str(upstream)], check=True)
    # The runner checks this particular commit as well as the frozen file hashes.
    commit = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    expected = json.loads((archive / 'evaluation/launch.json').read_text())['environment']['miniworld_revision']
    if commit != expected:
        raise ValueError(f'MiniWorld commit differs: {commit}')
    entries = json.loads((archive / 'manifests/copies.json').read_text())
    for row in entries:
        rel = Path(row['archive'])
        if rel.parts[0] not in {'weights', 'configs'}:
            continue
        original = Path(row['restore'])
        if original.is_absolute() or '..' in original.parts:
            raise ValueError(f'Unsafe project path: {original}')
        target = dest / original
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive / rel, target)
    # Include all archived project modules, upstream edits and scoring weights.
    shutil.copytree(archive / 'code', dest, dirs_exist_ok=True)
    recipe = json.loads((archive / 'configs/sealed-final-recipe-deterministic.json').read_text())
    for name, expected in recipe['source_sha256'].items():
        with (dest / name).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                raise ValueError(f'Frozen source mismatch: {name}')
    print(f'Restored inference layout at {dest}. Mount the two runtime environments and demo data as documented.')

if __name__ == '__main__':
    main()
