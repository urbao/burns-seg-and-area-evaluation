import os
import open3d as o3d


class Config:
    # --- Setup the data folder ---
    ROOT_FOLDER = r"./data/yu_zheng_with_clothes/"

    # --- Algorithm related parameters ---
    VOXEL_SIZE = 0.002
    ### Truncate the values if it's out of the SDF_TRUNC, meaning only keep the near-surface SDF
    SDF_TRUNC = 0.01
    MASKED_ONLY = False  ### Only reconstruct the masked section

    # --- Pre processing parameters ---
    BILATERAL_FILTER = False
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
    VISUALIZE_MESH_RESULT = False  ### Show the final generated mesh
    VISUALIZE_CAM_TRAJECTORY = False  ### Show the final cam trajectory, useful when trying to debug the camera pose shift
    SAVE_CAM_TRAJECTORY_VIDEO = True  ### Save the rendering process and the camera moving as video, suggest set to True

    @staticmethod
    def check_gpu():
        """Check if the GPU is available, if not, then fallback to use CPU"""
        if Config.USE_GPU and not o3d.core.cuda.is_available():
            print("Warning: CUDA not found! Fallback to CPU.")
            Config.USE_GPU = False
        return Config.USE_GPU
