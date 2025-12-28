import open3d as o3d
import numpy as np
from tqdm import tqdm
import cv2
from src.feature_extractor import FeatureExtractor


class GlobalRegistration:
    def __init__(self, voxel_size=0.002):
        self.voxel_size = voxel_size
        self.feat_extractor = FeatureExtractor(voxel_size=voxel_size)

    def execute(self, source_loader, target_loader, params):
        method = params["method"]
        do_vis = params.get("visualize_feats", False)

        # auto mode: first run RANSAC with SIFT keypoint detection(2D), if failed, then run the FPFH(3D)
        if method == "auto":
            trans, fitness = self._run_ransac_visual(
                source_loader,
                target_loader,
                "SIFT",
                params,
                do_vis,
            )

            if fitness > params["ransac_fitness_limit"]:
                tqdm.write(f"[Auto] SIFT successful")
                return trans

            tqdm.write(
                f"[Auto] SIFT fitness low ({fitness:.3f}). Fallback to FPFH (Geometry)..."
            )
            trans, fitness = self._run_ransac_geometry(
                source_loader,
                target_loader,
                params,
            )
            tqdm.write(f"[Auto] FPFH successful")
            return trans

        # SIFT mode (2D)
        elif method == "SIFT":
            trans, _ = self._run_ransac_visual(
                source_loader, target_loader, "SIFT", params, do_vis
            )
            tqdm.write(f"[Info] SIFT successful")
            return trans

        # ORB mode (2D)
        elif method == "ORB":
            trans, _ = self._run_ransac_visual(
                source_loader, target_loader, "ORB", params, do_vis
            )
            tqdm.write(f"[Info] ORB successful")
            return trans

        # FPFH mode (3D)
        elif method == "FPFH":
            trans, _ = self._run_ransac_geometry(source_loader, target_loader, params)
            return trans
        tqdm.write(f"[Info] FPFH successful")
        return np.identity(4)

    # performs the 2D keypoint detection either by SIFT or ORB
    def _run_ransac_visual(self, src_ldr, tgt_ldr, algo, p, visualize=False):
        src_K = src_ldr.get_intrinsics_matrix()
        tgt_K = tgt_ldr.get_intrinsics_matrix()

        if algo == "SIFT":
            src_pcd, src_f, src_img = self.feat_extractor.compute_sift(
                src_ldr.color_image,
                src_ldr.depth_image,
                src_K,
                visualize=visualize,
            )
            tgt_pcd, tgt_f, tgt_img = self.feat_extractor.compute_sift(
                tgt_ldr.color_image,
                tgt_ldr.depth_image,
                tgt_K,
                visualize=visualize,
            )
        else:
            src_pcd, src_f, src_img = self.feat_extractor.compute_orb(
                src_ldr.color_image, src_ldr.depth_image, src_K, visualize=visualize
            )
            tgt_pcd, tgt_f, tgt_img = self.feat_extractor.compute_orb(
                tgt_ldr.color_image, tgt_ldr.depth_image, tgt_K, visualize=visualize
            )

        if src_pcd is None or tgt_pcd is None:
            return np.identity(4), 0.0

        # display the keypoint detection results by user's preference
        if visualize:
            self._show_side_by_side(
                src_img, tgt_img, f"{algo} Detected: Left(Src) vs Right(Tgt)"
            )

        # execute the RANSAC based on the keypoint detection to find the most reliable transformation matrix
        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            src_pcd,
            tgt_pcd,
            src_f,
            tgt_f,
            mutual_filter=True,
            max_correspondence_distance=p["ransac_thresh"],
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(
                False
            ),
            ransac_n=3,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                    p["ransac_thresh"]
                ),
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(
                p["max_iter"], p["confidence"]
            ),
        )
        return result.transformation, result.fitness

    # performs the RANSAC for FPFH mode
    def _run_ransac_geometry(self, src_ldr, tgt_ldr, p):
        src_pts, _ = src_ldr.get_valid_point_clouds()
        tgt_pts, _ = tgt_ldr.get_valid_point_clouds()
        src_pcd = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(src_pts)
        ).voxel_down_sample(self.voxel_size)
        tgt_pcd = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(tgt_pts)
        ).voxel_down_sample(self.voxel_size)

        src_pcd, src_fpfh = self.feat_extractor.compute_fpfh(
            src_pcd,
            p["fpfh_rad_norm"],
            p["fpfh_rad_feat"],
        )
        tgt_pcd, tgt_fpfh = self.feat_extractor.compute_fpfh(
            tgt_pcd,
            p["fpfh_rad_norm"],
            p["fpfh_rad_feat"],
        )

        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            src_pcd,
            tgt_pcd,
            src_fpfh,
            tgt_fpfh,
            mutual_filter=True,
            max_correspondence_distance=p["ransac_thresh"],
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(
                False
            ),
            ransac_n=3,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                    p["ransac_thresh"]
                ),
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(
                p["max_iter"], p["confidence"]
            ),
        )
        return result.transformation, result.fitness

    def _show_side_by_side(self, img1, img2, title="Feature Comparison"):
        if img1 is None or img2 is None:
            return

        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        if h1 != h2:
            scale = h1 / h2
            new_w = int(w2 * scale)
            img2 = cv2.resize(img2, (new_w, h1))

        combined = np.hstack((img1, img2))

        scale_percent = 50
        width = int(combined.shape[1] * scale_percent / 100)
        height = int(combined.shape[0] * scale_percent / 100)
        resized = cv2.resize(combined, (width, height), interpolation=cv2.INTER_AREA)

        print(f"  > [Visualizer] {title}. Press 'SPACE' to continue...")
        while True:
            cv2.imshow(title, resized)
            key = cv2.waitKey(10)
            if key == 32:
                break
        cv2.destroyWindow(title)
