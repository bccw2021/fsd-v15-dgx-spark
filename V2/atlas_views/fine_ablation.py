"""One extra offline arm: clean cache plus the velocity correction (the online "fine" mode).

The sealed five-arm benchmark in ``schedule.ARMS`` and every source hash recorded in
``runs/v2-atlas-views-20261209`` stay untouched. This module only supplies the comparison
that the previous round was missing: it never changes the sampler, the weights or the
default service. Offline inputs are read from the sealed run directory, read-only.
"""
from dataclasses import asdict
from pathlib import Path

from .schedule import ARMS, Options, options as sealed_options

ARM = "cache_velocity"
FINE = Options(True, True, False)
CASES = ("day-pan_left", "night-pan_right", "day-orbit_left", "night-orbit_right")


def options(mode, online=False):
    """Resolve the added arm; every other name is forwarded unchanged."""
    if mode == ARM:
        return FINE
    return sealed_options(mode, online)


def install(module=None):
    """Point the engine's module-level ``options`` lookup at the resolver above."""
    if module is None:
        from . import runtime as module
    if getattr(module, "_fine_installed", False):
        return module
    module._fine_original = getattr(module, "_fine_original", module.options)
    module.options = options
    module._fine_installed = True
    return module


def main(argv=None):
    import argparse

    from . import runtime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cases", nargs="*", default=list(CASES))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    unknown = [c for c in args.cases if c not in CASES]
    if unknown:
        raise SystemExit(f"Unknown case(s): {unknown}. Choose from {list(CASES)}")

    install(runtime)
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    engine = runtime.Engine()
    here = Path(__file__).parent
    code = {
        path.name: runtime.sha(path)
        for path in sorted(here.glob("*.py"))
        if path.stem in ("runtime", "geometry", "detail", "schedule", "inputs",
                         "benchmark", "fine_ablation", "fine_quality")
    }
    runtime.save(root / "environment.json", dict(
        **engine.provenance, code=code, arm=ARM, options=asdict(FINE),
        seed=args.seed, cases=list(args.cases),
        sealed_run="runs/v2-atlas-views-20261209",
        note="Offline inputs come from the sealed five-arm run, read-only. "
             "Only this arm is generated; the sealed arms are not rerun.",
    ))
    done = {}
    for key in args.cases:
        source, motion = key.split("-")
        out = root / key / ARM
        if not (out / "result.json").exists():
            print("Begin", key, ARM, flush=True)
            metrics = engine.run(source, motion, ARM, args.seed, out, offline=True)
            print(key, ARM, metrics["seconds"]["total"], metrics["trace"]["inactive_nonzero_t"],
                  metrics["rgb_sha"][:10], flush=True)
        done[key] = runtime.sha(out / "result.json")
    runtime.save(root / "complete.json", done)
    print("done", root, len(done), "cases", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
