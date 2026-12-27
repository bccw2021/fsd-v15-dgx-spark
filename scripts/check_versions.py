#!/usr/bin/env python3
"""版本注册表校验。

用法：
    python3 -B scripts/check_versions.py          # 校验，有问题返回 1
    python3 -B scripts/check_versions.py --list   # 打印登记表

注册表在 versions/registry.json，规则见仓库根目录 VERSIONS.md。
本脚本只读文件系统，不改任何文件。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "versions" / "registry.json"
VERSION_KINDS = {"v1", "miniworld", "v2", "v3", "v4", "shared"}


def load_registry() -> dict:
    with REGISTRY.open(encoding="utf-8") as handle:
        return json.load(handle)


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def docs_files() -> list[str]:
    """docs/ 下全部文件，排除 images 之外的缓存。"""
    base = ROOT / "docs"
    return sorted(rel(p) for p in base.rglob("*") if p.is_file())


def run_dirs() -> list[str]:
    base = ROOT / "runs"
    return sorted(rel(p) for p in base.iterdir() if p.is_dir())


def check() -> tuple[list[str], list[str]]:
    """返回 (问题, 提示)。问题会让校验失败，提示不会。"""
    data = load_registry()
    problems: list[str] = []
    warnings: list[str] = []

    versions = data.get("versions", {})
    unknown = set(versions) - VERSION_KINDS
    if unknown:
        problems.append(f"versions 出现未知版本名：{sorted(unknown)}")

    # 1. versions.*.paths 里登记的路径必须存在
    for name, entry in versions.items():
        for role, paths in entry.get("paths", {}).items():
            if not isinstance(paths, list):
                problems.append(f"versions.{name}.paths.{role} 不是列表")
                continue
            for item in paths:
                if not (ROOT / item).exists():
                    problems.append(f"versions.{name}.paths.{role} 路径不存在：{item}")

    # 2. 文档必须逐个登记
    documents = data.get("documents", {})
    for name, meta in documents.items():
        if not (ROOT / name).is_file():
            problems.append(f"documents 登记的文档不存在：{name}")
        bad = set(meta.get("versions", [])) - VERSION_KINDS
        if bad:
            problems.append(f"documents[{name}] 版本名未知：{sorted(bad)}")
        if not meta.get("kind"):
            problems.append(f"documents[{name}] 缺少 kind")
    on_disk = set(docs_files())
    registered = set(documents)
    for missing in sorted(on_disk - registered):
        problems.append(f"docs/ 下未登记的文档：{missing}")

    # 3. 实验目录必须逐个登记
    experiments = data.get("experiments", {})
    pending = set(data.get("pending_removal", []))
    for name, meta in experiments.items():
        if not (ROOT / name).exists():
            problems.append(f"experiments 登记的实验目录不存在：{name}")
        if meta.get("version") not in VERSION_KINDS:
            problems.append(f"experiments[{name}] 版本名未知：{meta.get('version')}")
    for missing in sorted(set(run_dirs()) - set(experiments) - pending):
        problems.append(f"runs/ 下未登记的目录：{missing}")
    for name in sorted(pending & set(run_dirs())):
        warnings.append(f"待删除目录仍存在：{name}")

    # 4. 版本条目必须能被实验反查
    declared = {name: set() for name in versions}
    for name, meta in experiments.items():
        if meta.get("version") in declared:
            declared[meta["version"]].add(name)
    for name, entry in versions.items():
        listed = set(entry.get("paths", {}).get("runs", []))
        absent = declared[name] - listed
        if absent:
            problems.append(f"versions.{name}.paths.runs 漏列实验：{sorted(absent)}")

    return problems, warnings


def summarize() -> None:
    data = load_registry()
    print(f"{'版本':<10} {'实验数':>6} {'状态':<24} 标题")
    print("-" * 78)
    for name, entry in data["versions"].items():
        count = sum(1 for m in data["experiments"].values() if m["version"] == name)
        print(f"{name:<10} {count:>6} {entry.get('status', ''):<24} {entry.get('title', '')}")
    print()
    print(f"文档登记 {len(data['documents'])} 个，runs 目录 {len(run_dirs())} 个。")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="打印版本与实验统计")
    args = parser.parse_args(argv)

    if args.list:
        summarize()
        return 0

    problems, warnings = check()
    for line in warnings:
        print(f"  · {line}")
    if not problems:
        summarize()
        print("校验通过：所有登记路径存在，docs 与 runs 无遗漏。")
        return 0

    for line in problems:
        print(f"  ! {line}")
    print(f"\n共 {len(problems)} 处问题。登记到 versions/registry.json 后重跑。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
