import open3d as o3d
import os


class Config:
    # --- the input data type ---
    ### valid options: `sequential`, `global registration`
    ### sequential: the input RGB-D between each other is frame by frame like a stream, therefore, using the TSDF fusion to reconstruct.
    ### global registration: the input RGB-D between each other is not sequential, meaning the data count will be small and not continous in the camera position.
    ### Thefore, using the RANSAC, FPFH, SIFT... to detect keypoint and implement the multi-view registration to reconstruce the final point cloud.
    INPUT_MODE = "global registration"

    # --- Reconstruction Method Parameters [NEW] ---
    ### Options: "TSDF" (Default, for fusion) or "Poisson" (Screened Poisson Surface Reconstruction)
    RECONSTRUCTION_METHOD = "Poisson"

    ### Poisson specific parameters
    POISSON_DEPTH = 9  # Depth of the octree (higher = more detail but more noise)
    POISSON_MIN_DENSITY = 0.1  # Remove low density vertices (filtering bubbles)

    # --- non-continous mode reconstruction parameters ---
    FEATURE_EXTRACT = "auto"  ## valid options: `SIFT`, `ORB`, `FPFH`, and `auto`. The default `auto` utilizes the hybrid method for 2D and 3D feature extraction
    ### RANSAC Parameters
    ### Distance threshold for RANSAC (usually 1.5x - 2x voxel size for FPFH, slightly larger for SIFT)
    RANSAC_DISTANCE_THRESHOLD = 0.025  # 1.5cm
    RANSAC_MAX_ITER = 4000000  # High iteration count for robustness [cite: 254, 680]
    RANSAC_CONFIDENCE = 0.999  # 99.9% confidence

    ### Feature Specifics
    FPFH_RADIUS_NORMAL = 0.01  # 1cm for normal estimation
    FPFH_RADIUS_FEATURE = 0.02  # 2cm for FPFH scope

    # --- Setup the data folder ---
    ROOT_FOLDER = "./data/discrete/"

    # --- Algorithm related parameters ---
    VOXEL_SIZE = 0.001
    ### Truncate the values if it's out of the SDF_TRUNC, meaning only keep the near-surface SDF
    SDF_TRUNC = 0.005
    MASKED_ONLY = False  ### Only reconstruct the masked section
    MIN_ALLOWED_FITNESS = 0.4  ### only add the frame if the registration fitness value is above the threshold

    # --- Pre processing parameters ---
    BILATERAL_FILTER = True
    CENTROID_DIST_OUTLIERS_FILTER = False
    STATISTICAL_OUTLIERS_FILTER = False
    RADIUS_OUTLIERS_FILTER = False
    DBSCAN_OUTLIERS_FILTER = False

    # --- Post processing parameters (turn off if prefer quicker response) ---
    RM_DUPLICATES_AND_DEGENERATE_FACES = False
    APPLY_LAPLACIAN_FILTER = True

    # --- GPU Used or not ---
    USE_GPU = True

    # --- Visualization and Export Setting ---
    VISUALIZE_MESH_RESULT = True  ### Show the final generated mesh
    VISUALIZE_CAM_TRAJECTORY = False  ### Show the final cam trajectory, useful when trying to debug the camera pose shift
    SAVE_CAM_TRAJECTORY_VIDEO = True  ### Save the rendering process and the camera moving as video, suggest set to True
    VISUALIZE_FEATURE_EXTRACTION = False  ### If True, will pop up a window showing detected keypoints for each frame during extraction

    @staticmethod
    def check_gpu():
        """Check if the GPU is available, if not, then fallback to use CPU"""
        if Config.USE_GPU and not o3d.core.cuda.is_available():
            print("Warning: CUDA not found! Fallback to CPU.")
            Config.USE_GPU = False
        return Config.USE_GPU
