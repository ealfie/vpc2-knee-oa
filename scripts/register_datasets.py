from pathlib import Path
import argparse

import wandb


def register_datasets(base_dir: Path):
    wandb.init(project="knee-oa", job_type="data_registration")

    train_artifact = wandb.Artifact(name="train_data", type='dataset')
    train_artifact.add_dir(str(base_dir / "train"))
    wandb.log_artifact(train_artifact)

    val_artifact = wandb.Artifact(name="val_data", type='dataset')
    val_artifact.add_dir(str(base_dir / "val"))
    wandb.log_artifact(val_artifact)

    test_artifact = wandb.Artifact(name="test_data", type='dataset')
    test_artifact.add_dir(str(base_dir / "test"))
    wandb.log_artifact(test_artifact)
    wandb.finish()
    print("Datasets registered successfully with Weights & Biases.")


def parse_arguments():

    parser = argparse.ArgumentParser(description="Register datasets with Weights & Biases")
    parser.add_argument(
        "--base_dir",
        type=Path,
        required=True,
        help="Base directory containing train, val, and test subdirectories"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    register_datasets(args.base_dir)