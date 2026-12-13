"""Train one paper configuration on locally prepared nuScenes data."""
import argparse

from imu_pose.config import load_config
from imu_pose.differential_training import train_differential_operator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train_differential_operator(
        load_config(args.config),
        args.data_root,
        args.output,
        device=args.device,
        init_checkpoint=args.init_checkpoint,
    )


if __name__ == "__main__":
    main()
