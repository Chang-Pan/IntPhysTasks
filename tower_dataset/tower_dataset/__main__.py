"""Run with python -m tower_dataset --config configs/stack.json."""
import argparse
import sys

from .config import load_config
from .generate import generate


def main():
    p = argparse.ArgumentParser(description="Generate stack or overhang trajectories using MuJoCo.")
    p.add_argument("--config", required=True, help="JSON configuration path")
    p.add_argument("--output-root", help="Override output_root")
    p.add_argument("--smoke", action="store_true", help="Save one scene per requested block count; keep configured duration/fps")
    args = p.parse_args()
    try:
        cfg = load_config(args.config)
        if args.output_root:
            cfg["output_root"] = args.output_root
        if args.smoke:
            cfg["scenes_per_count"] = 1
        path = generate(cfg, progress=True)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"generation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Saved dataset: {path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
