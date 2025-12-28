from src.pipelines.base_pipeline import BasePipeline


class PipelineRunner:
    def __init__(self, pipeline: BasePipeline):
        self.pipeline = pipeline

    def run(self):
        self.pipeline.run_all()
