import tyro
import json
from typing import Optional
from dataclasses import dataclass


@dataclass
class Args:
    config: Optional[str] = None
    arg1: str = "default_value"
    arg2: int = 0
    arg3: bool = False


def load_args():
    partial_args = tyro.cli(Args, positional=False, known_only=True)

    if partial_args.config:
        with open(partial_args.config, "r") as f:
            config_data = json.load(f)
        args = tyro.cli(Args, default=config_data)
    else:
        args = tyro.cli(Args)
    return args


if __name__ == "__main__":
    load_args()
