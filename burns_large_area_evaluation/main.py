from config import Config
from src.pipeline import (
    ReconstructionPipelineContinousMode,
    ReconstructionPipelineNonContinousMode,
)
import os


def main():
    cfg = Config()

    if cfg.INPUT_MODE == "continous":
        continuousPipeline = ReconstructionPipelineContinousMode(cfg)
        continuousPipeline.run_all()
    elif cfg.INPUT_MODE == "non-continous":
        nonContinuousPipeline = ReconstructionPipelineNonContinousMode(cfg)
        nonContinuousPipeline.run_all()
    else:
        print(
            f"[ERROR] Unknown {cfg.INPUT_MODE} is not supported\nOnly either `continous` or `non-continous` mode is supported."
        )


if __name__ == "__main__":
    main()
