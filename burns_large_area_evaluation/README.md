# Project Execution Flow

This document outlines the code execution flow for the 3D reconstruction project. The pipeline starts from `main.py` and branches based on the selected pipeline strategy.

## Main Entry Point

The program is initiated from `main.py`, which parses configuration from `config.py` and command-line arguments. The most important argument is `--pipeline`, which can be set to either `non_sequential` or `sequential`.

- `main.py` -> `config.py` (Loads configuration)
- `main.py` -> Instantiates `NonSequentialPipeline` OR `SequentialPipeline` based on arguments.
- `main.py` -> `pipeline.run_all()`

## Pipeline Implementations

Both pipelines follow the same high-level structure defined in `src/pipelines/base_pipeline.py`:

`run_all()` -> `load_data()` -> `run_registration()` -> `run_fusion()` -> `export_results()`

The key difference lies in the implementation of `run_registration()`.

---

### Non-Sequential Pipeline (`non_sequential`)

This pipeline is designed for robustness and can handle frames that are out of order or far apart. It uses a two-step registration process: coarse global alignment followed by fine-tuning.

**File Path:** `src/pipelines/non_sequential_pipeline.py`

**Execution Flow:**

1.  **`run_registration()`** (in `non_sequential_pipeline.py`)
    -   **`-> GlobalRegistration.execute()`** (from `src/registration/global_registration.py`)
        -   Performs coarse alignment using RANSAC on features.
        -   Features used: SIFT, ORB, or FPFH.
    -   **`-> PairwiseRegistration.register()`** (from `src/registration/pairwise_registration.py`)
        -   Performs fine alignment using a multi-scale Iterative Closest Point (ICP) algorithm.
        -   Refines the coarse alignment from the previous step.
    -   **`-> o3d.pipelines.registration.global_optimization()`**
        -   Optimizes the entire pose graph to distribute and minimize errors globally.

2.  **`run_fusion()`**
    -   **`-> TSDFStrategy.run()`** (from `src/strategies/tsdf_strategy.py`) for TSDF-based meshing.
    -   **`-> PoissonStrategy.run()`** (from `src/strategies/poisson_strategy.py`) for Poisson-based meshing.

---

### Sequential Pipeline (`sequential`)

This is a lightweight, faster pipeline designed for clean, ordered data (like a smooth video) where each frame is very close to the next. It skips the expensive global registration step.

**File Path:** `src/pipelines/sequential_pipeline.py`

**Execution Flow:**

1.  **`run_registration()`** (in `sequential_pipeline.py`)
    -   **`-> PairwiseRegistration.register()`** (from `src/registration/pairwise_registration.py`)
        -   Directly performs fine alignment using multi-scale ICP between the current frame and the last successfully registered frame.
    -   **`-> o3d.pipelines.registration.global_optimization()`**
        -   Optimizes the entire pose graph at the end to distribute and minimize errors.

2.  **`run_fusion()`**
    -   (Same as Non-Sequential Pipeline)
