from config import Config
from src.pipeline import ReconstructionPipeline
import os

def main():
    cfg = Config()
    
    pipeline = ReconstructionPipeline(cfg)
    pipeline.run_all()
    

if __name__ == "__main__":
    main()
