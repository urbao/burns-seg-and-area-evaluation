import open3d as o3d
import os


class Config:
    # --- Input and General Settings ---
    PIPELINE_TYPE = "non-sequential"  # 'sequential' or 'non-sequential'
    ROOT_FOLDER = "./data/test/non-sequential-multi-pic"
    USE_GPU = True

    class General:
        VOXEL_SIZE = 0.003  # unit: m
        SDF_TRUNC = 0.006  # unit: m
        MASKED_ONLY = False  # only set to true if we want to use the masked point cloud to reconstruct
        ICP_FITNESS_LIMIT = 0.2  # drop those frames whose fitness is below this threshold, meaning the frame might be corrupted
        RANSAC_FITNESS_LIMIT = 0.5  # switch to FPFH for keypoint detection if the RANSAC fitness is below this threshold (only work iff INPUT_MODE is non-sequential and FEATURE_EXTRACT is auto)

    class Preprocessing:
        BILATERAL_FILTER = True
        CENTROID_DIST_OUTLIERS_FILTER = False
        STATISTICAL_OUTLIERS_FILTER = True
        RADIUS_OUTLIERS_FILTER = False
        DBSCAN_OUTLIERS_FILTER = False

    class Postprocessing:
        RM_DUPLICATES_AND_DEGENERATE_FACES = False  # make the reconstructed object cleaner by removing extra mesh
        APPLY_LAPLACIAN_FILTER = True  # make the generated mesh smoother

    class Reconstruction:
        METHOD = "TSDF"  # "TSDF" or "Poisson"

        class Poisson:
            DEPTH = 9  # poisson surface reconstruction parameter, only valid iff the Reconstruction.METHOD is set to Poisson
            MIN_DENSITY = 0.1

    class Registration:
        FEATURE_EXTRACT = "auto"  # 'SIFT', 'ORB', 'FPFH', 'auto'

        class Ransac:
            DISTANCE_THRESHOLD = 0.025
            MAX_ITER = 40000000
            CONFIDENCE = 0.999

        class Fpfh:
            RADIUS_NORMAL = 0.01
            RADIUS_FEATURE = 0.02

    class Visualization:
        VISUALIZE_MESH_RESULT = True
        VISUALIZE_CAM_TRAJECTORY = True
        SAVE_CAM_TRAJECTORY_VIDEO = True
        CAM_TRAJECTORY_STEP = 1  # the step of drawing camera trajectory, only draw for every n step of camera poses.
        COLORFUL_FRUSTUMS = True
        VISUALIZE_FEATURE_EXTRACTION = False

    @staticmethod
    def check_gpu():
        """Check if the GPU is available, if not, then fallback to use CPU"""
        if Config.USE_GPU and not o3d.core.cuda.is_available():
            print("Warning: CUDA not found! Fallback to CPU.")
            Config.USE_GPU = False
        return Config.USE_GPU
