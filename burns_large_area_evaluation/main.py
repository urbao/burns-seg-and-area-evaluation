from config import Config
from src.pipeline import ReconstructionPipeline

def main():
    cfg = Config()
    
    pipeline = ReconstructionPipeline(cfg)

    try:
        pipeline.run_all()
    except Exception as e:
        print(f"Reconstruction failed: {e}")

if __name__ == "__main__":
    main()