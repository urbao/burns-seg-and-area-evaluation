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