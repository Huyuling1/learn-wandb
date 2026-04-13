import argparse
import subprocess
from pathlib import Path

import wandb
import yaml


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a W&B sweep whose project defaults to the current git commit hash."
    )
    parser.add_argument("--config", default="sweep.yaml")
    parser.add_argument("--project", default=None)
    parser.add_argument("--entity", default=None)
    return parser.parse_args()


def get_git_commit_hash():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return result.stdout.strip() or None


def main():
    args = parse_args()
    sweep_path = Path(args.config)
    with sweep_path.open("r", encoding="utf-8") as f:
        sweep_config = yaml.safe_load(f)

    project = args.project or get_git_commit_hash() or sweep_config.get("project")
    entity = args.entity or sweep_config.get("entity")

    # The project is bound at sweep creation time, so we override it here.
    sweep_config.pop("project", None)
    sweep_id = wandb.sweep(sweep_config, entity=entity, project=project)

    target = f"{entity}/{project}/{sweep_id}" if entity else f"{project}/{sweep_id}"
    print(target)


if __name__ == "__main__":
    main()
