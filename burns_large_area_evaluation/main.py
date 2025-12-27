from config import Config
from src.pipeline import (
    SequentialReconstruction,
    GlobalRegistrationReconstruction,
)
import os


def main():
    cfg = Config()

    if cfg.INPUT_MODE == "sequential":
        pipeline = SequentialReconstruction(cfg)
        pipeline.run_all()
    elif cfg.INPUT_MODE == "global registration":
        pipeline = GlobalRegistrationReconstruction(cfg)
        pipeline.run_all()
    else:
        print(
            f"[ERROR] Unknown {cfg.INPUT_MODE} is not supported\nOnly either `sequential` or `global registration` mode is supported."
        )


if __name__ == "__main__":
    main()
