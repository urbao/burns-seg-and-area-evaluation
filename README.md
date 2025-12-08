# Burn Segmentation and Area Evaluation

This repository contains a collection of projects for segmenting burn wounds from images and evaluating their surface area. The project is divided into four main components:

- **`burns_binary_segmentation`**: Binary segmentation of burn wounds (burn vs. non-burn).
- **`burns_multiclass_segmentation`**: Multi-class segmentation of burn wounds by degree.
- **`burns_area_evaluation`**: Calculation of burn surface area from 3D reconstructions.
- **`burns_large_area_evaluation`**: Evaluation of large burn areas, likely from video or multiple images.

---

## `burns_binary_segmentation`

This component focuses on the binary segmentation of burn wounds, distinguishing between burned and non-burned skin.

### Key Features:

- **Dataset**: A combined dataset from two Roboflow Universe datasets, with annotations manually verified by a physician from NCKU Hospital.
- **Models**: The project experiments with various deep learning models for segmentation, including:
  - ResNet34-UNet (v0.0-v0.7)
  - ResNet50-UNet (v0.8)
  - EfficientNet-b0-UNet (v0.9)
  - EfficientNet-b1-UNet (v0.10)
  - InceptionV4-UNet (v0.11)
- **Training**: The notebooks explore different loss functions (Dice, Focal, Tversky, Lovasz) and training techniques like Automatic Mixed-Precision (AMP) to optimize performance and reduce training time.
- **Inference**: A notebook is provided to load trained models and evaluate their performance on the test set.

---

## `burns_multiclass_segmentation`

This component extends the segmentation task to multiple classes, aiming to classify burn wounds by their degree (e.g., first, second, third degree).

### Key Features:

- **Dataset**: A dataset with degree-specific annotations, created by combining multiple open datasets.
- **Data Cleaning**: The project includes a rigorous data cleaning process to improve annotation accuracy. This involves:
  - Splitting the dataset into two subsets (A and B).
  - Training a model on set A to make predictions on set B, and vice-versa.
  - Filtering out data with low IoU and Dice coefficients, indicating potential mislabeling.
  - The filtered data is then combined to create a cleaner, more reliable dataset.
- **Models**: The project experiments with different models for multi-class segmentation, including:
  - ResNet34-UNet
  - ResNet50-UNet
  - ResNet101-UNet
  - ResNet34-UNet++
- **Inference**: Notebooks are provided for running inference on the test set and for the NCKUH dataset.

---

## `burns_area_evaluation`

This component is dedicated to calculating the surface area of burn wounds. It uses 3D reconstruction techniques to create a mesh of the affected area and then calculates the surface area.

### Key Features:

- **3D Reconstruction**: The project implements and evaluates several surface reconstruction algorithms:
  - Ball Pivoting
  - Delaunay Triangulation
  - Poisson Surface Reconstruction
- **Data**: The project uses both simulated arm wound data and real data, which includes RGB images, depth files, and masks.
- **Workflow**:
  1. Load RGB, depth, and mask data.
  2. Preprocess the data.
  3. Apply a surface reconstruction algorithm to create a 3D mesh.
  4. Calculate the surface area of the mesh.
- **Manual Masking**: A MATLAB script is provided for manually creating masks for the region of interest (ROI).

---

## `burns_large_area_evaluation`

This component extends the burn area evaluation to larger body surfaces, which may involve processing video streams or sequences of images.

### Key Features:

- **TSDF Fusion**: The project uses Truncated Signed Distance Function (TSDF) fusion to integrate depth data from multiple camera poses into a single, coherent 3D model.
- **Registration**: Implements techniques to register and align point clouds from different frames.
- **Pipeline**: A complete pipeline is provided to:
  1. Load a sequence of images.
  2. Preprocess the data.
  3. Register the point clouds.
  4. Fuse the registered point clouds into a TSDF volume.
  5. Reconstruct a mesh from the TSDF volume.
- **Video Creation**: A script is included to create a video from a sequence of images.
- **Configuration**: The project is configurable through a `config.py` file, allowing for easy adjustment of parameters for different datasets and scenarios.

---

## Installation: Open3D with CUDA Support (Windows)

Standard `pip install open3d` on Windows does not support CUDA. To enable GPU acceleration (required for `burns_large_area_evaluation` TSDF fusion), Open3D must be built from source or installed via a custom-built wheel.

### Prerequisites

* **OS**: Windows 10/11 (x64)
* **GPU**: NVIDIA GPU with CUDA support (e.g., RTX 30xx/40xx)
* **CUDA Toolkit**: v11.8 (Recommended for compatibility)
* **Python**: 3.8 - 3.11 (Ensure version matches the build environment)

---

### Option 1: Quick Install (Using Pre-built Wheel)

If you have already compiled Open3D and saved the `.whl` file, you can install it directly without rebuilding.</br>
*p.s. The pre-built wheel file is provided in the repo, and it's built in the following setup:* </br>
> - Windows 11 OS
> - RTX 4060 GPU Laptop
> - Python=3.10 created using `conda`
> - Visual Studio 2019
> - CUDA Toolkit 11.8 from https://developer.nvidia.com/cuda-11-8-0-download-archive
> - Git installed
> - CMake=3.26.4 from https://github.com/Kitware/CMake/releases/tag/v3.26.4
> - retrieve the Open3D repo from https://github.com/isl-org/Open3D

1.  **Install CUDA Toolkit 11.8**: Ensure the CUDA runtime is installed on the target machine.
2.  **Install Python**: Use the same version used during compilation (e.g., Python 3.10).
3.  **Install via Pip**:
    ```bash
    # Uninstall existing cpu-only version if present
    pip uninstall open3d -y

    # Install the custom GPU wheel
    pip install path/to/your_saved_wheel/open3d-0.19.0-cp310-cp310-win_amd64.whl
    ```
4.  **Verify Installation**:
    ```python
    import open3d as o3d
    print(o3d.core.cuda.is_available())  # Should return True
    ```

---

### Option 2: Build from Source (The Hard Way)

If you need to re-compile Open3D (e.g., for a new Python version or GPU architecture), follow these steps strictly to avoid common Windows build errors.

#### 1. Build Tools Requirements
* **CUDA Toolkit**: Suggest to install v11.8
* **Visual Studio 2019 (VS16)**: Must install the `"Desktop development with C++"` workload.
* **CMake**: v3.26 or higher.
* **Git**: Ensure it is installed.

#### 2. Clone Repository
Do not download the ZIP. Use git with recursive submodules.</br>
*Official Tutorial:* https://www.open3d.org/docs/latest/compilation.html#compilation-unix-python
```bash
# clone the Open3D repo from official GitHub page
git clone --recursive [https://github.com/isl-org/Open3D](https://github.com/isl-org/Open3D)
cd Open3D
mkdir build
cd build
```
```bash
# Use this to generate the build the project from source code
# update the CUDA number based on your CUDA architecture
# make sure te utf-8 is set, so the later install process will not have Chinese char issue
cmake -G "Visual Studio 16 2019" -A x64 ^
      -DBUILD_CUDA_MODULE=ON ^
      -DCUDA_ARCHITECTURES=89 ^
      -DBUILD_PYTHON_MODULE=ON ^
      -DPYTHON_EXECUTABLE="您的Python路徑" ^
      -DCMAKE_INSTALL_PREFIX="C:\Open3D_Install" ^
      -DCMAKE_CXX_FLAGS="/utf-8" ^
      -DCMAKE_C_FLAGS="/utf-8" ^
      -DCMAKE_BUILD_TYPE=Release ^
      ..
```
```bash
# install the Open3D and the pybind to enable pip version Open3D
# highly recommend to set the parellel param based on your PC's capability because the installation time is long
cmake --build . --config Release --target install --parallel 14
```

#### After the installation is completed, go and check if the `./Open3D/build/lib/python_package/pip_package/XXXX.whl` wheel file is existed. If yes, then run the `pip install XXXX.whl` to install the CUDA supported Pip version Open3D.
