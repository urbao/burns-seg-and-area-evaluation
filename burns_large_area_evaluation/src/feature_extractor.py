import open3d as o3d
import numpy as np
import cv2
import copy


class FeatureExtractor:
    """
    Implements the hybrid feature extraction strategy proposed by Wang et al. (2014)[cite: 40].
    This class handles:
    1. 2D Texture Features (SIFT/ORB) with 3D Back-projection[cite: 143, 165].
    2. 3D Geometric Features (FPFH) for textureless regions[cite: 166].
    """

    def __init__(self, voxel_size=0.002):
        self.voxel_size = voxel_size
        # SIFT is recommended by the paper for its robustness to scale and rotation [cite: 165]
        self.sift = cv2.SIFT_create()
        # ORB is a faster alternative
        self.orb = cv2.ORB_create(nfeatures=1000)

    def compute_fpfh(self, pcd, radius_normal, radius_feature):
        """
        Compute Fast Point Feature Histograms (FPFH) - Geometry based feature.
        This is crucial for robust registration in textureless regions[cite: 6, 40].
        """
        pcd_temp = copy.deepcopy(pcd)

        # Estimate normals if not already present (required for FPFH)
        pcd_temp.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
        )

        # Compute FPFH features
        fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            pcd_temp,
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100),
        )
        return pcd_temp, fpfh

    def _project_keypoints_to_3d(
        self, kps, des, depth_img, intrinsic_matrix, depth_scale=1.0
    ):
        """
        Helper function to back-project 2D keypoints to 3D space using depth map.
        """
        fx = intrinsic_matrix[0, 0]
        fy = intrinsic_matrix[1, 1]
        cx = intrinsic_matrix[0, 2]
        cy = intrinsic_matrix[1, 2]

        points_3d = []
        valid_descriptors = []

        depth_h, depth_w = depth_img.shape

        for i, kp in enumerate(kps):
            u, v = int(kp.pt[0]), int(kp.pt[1])

            # Boundary check
            if u < 0 or u >= depth_w or v < 0 or v >= depth_h:
                continue

            d = depth_img[v, u]

            # Check for valid depth (non-zero)
            if d <= 0:
                continue

            # Back-projection formula
            z = d * depth_scale
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy

            points_3d.append([x, y, z])
            valid_descriptors.append(des[i])

        if not points_3d:
            return None, None

        # Convert to Open3D format
        pcd_feat = o3d.geometry.PointCloud()
        pcd_feat.points = o3d.utility.Vector3dVector(np.array(points_3d))

        # Features need to be (dim, N) - Transpose for Open3D
        features = np.array(valid_descriptors).T
        feature_o3d = o3d.pipelines.registration.Feature()
        feature_o3d.data = features

        return pcd_feat, feature_o3d

    def compute_sift(self, color_img, depth_img, intrinsic_matrix, visualize=False):
        """
        Compute SIFT features and project to 3D.
        Paper Reference: Section IV-A[cite: 165].
        """
        # Convert to grayscale
        if len(color_img.shape) == 3:
            gray = cv2.cvtColor(color_img, cv2.COLOR_RGB2GRAY)
        else:
            gray = color_img

        kps, des = self.sift.detectAndCompute(gray, None)

        if kps is None or len(kps) == 0:
            return None, None

        if visualize:
            vis_img = cv2.drawKeypoints(
                color_img, kps, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
            )
        else:
            vis_img = None

        pcd, feat = self._project_keypoints_to_3d(
            kps, des, depth_img, intrinsic_matrix, depth_scale=1.0
        )
        return pcd, feat, vis_img

    def compute_orb(self, color_img, depth_img, intrinsic_matrix, visualize=False):
        """Compute ORB features and project to 3D."""
        if len(color_img.shape) == 3:
            gray = cv2.cvtColor(color_img, cv2.COLOR_RGB2GRAY)
        else:
            gray = color_img

        kps, des = self.orb.detectAndCompute(gray, None)

        if kps is None or len(kps) == 0:
            return None, None

        if visualize:
            vis_img = cv2.drawKeypoints(
                color_img, kps, None, color=(0, 255, 0), flags=0
            )
        else:
            vis_img = None
        pcd, feat = self._project_keypoints_to_3d(
            kps, des, depth_img, intrinsic_matrix, depth_img=1.0
        )
        return pcd, feat, vis_img
