from config import Config
from src.pipelines.sequential_pipeline import SequentialPipeline
from src.pipelines.non_sequential_pipeline import NonSequentialPipeline
from src.pipeline_runner import PipelineRunner
import os


def main():
    cfg = Config()

    ### define the pipeline based on the user's configuration
    if cfg.PIPELINE_TYPE == "sequential":
        pipeline = SequentialPipeline(cfg)
    elif cfg.PIPELINE_TYPE == "non-sequential":
        pipeline = NonSequentialPipeline(cfg)
    else:
        print(f"[ERROR] Unknown {cfg.PIPELINE_TYPE} is not supported\nOnly either `sequential` or `non-sequential` mode is supported.")
        return

    ### run the pipeline to reconstruct the 3D model
    runner = PipelineRunner(pipeline)
    runner.run()


if __name__ == "__main__":
    main()
