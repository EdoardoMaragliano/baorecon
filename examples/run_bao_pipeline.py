"""Run the end-to-end BAO reconstruction pipeline from a YAML or INI config file."""

from __future__ import annotations

import argparse

from baorecon.pipeline import ReconstructionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the BAO reconstruction pipeline from a config file.")
    parser.add_argument(
        "config",
        help="Path to the config file: YAML (see bao_pipeline_example.yaml) or INI (see bao_pipeline_parfile.ini)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pipeline = ReconstructionPipeline(args.config)
    saved_paths = pipeline.run()
    for name, path in saved_paths.items():
        print("Saved {0}: {1}".format(name, path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
