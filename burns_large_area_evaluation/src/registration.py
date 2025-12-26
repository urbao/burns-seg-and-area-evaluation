import open3d as o3d
import numpy as np
from tqdm import tqdm
import cv2
from src.feature_extractor import FeatureExtractor


class PointCloudRegistration:
    def __init__(self, voxel_size=0.002, use_gpu=False):
        self.voxel_size = voxel_size
        self.use_gpu = use_gpu
        self.device = (
            o3d.core.Device("CUDA:0")
            if (use_gpu and o3d.core.cuda.is_available())
            else o3d.core.Device("CPU:0")
        )

        ## Init the FeatureExtractor
        self.feat_extractor = FeatureExtractor(voxel_size=voxel_size)

        if self.use_gpu and not o3d.core.cuda.is_available():
            print(
                "Warning: GPU requested but not available. Registration falling back to CPU."
            )
            self.use_gpu = False
            self.device = o3d.core.Device("CPU:0")

    def pairwise_registration(self, source_legacy, target_legacy):
        """
        執行兩兩配準 (自動切換 CPU/GPU)
        """
        # -------------------------------------------------------------------------
        # 1. GPU 模式 (Tensor API) - 速度快，適合有顯卡
        # -------------------------------------------------------------------------
        if self.use_gpu:
            try:
                # 轉 Tensor
                source_t = o3d.t.geometry.PointCloud.from_legacy(
                    source_legacy, device=self.device
                )
                target_t = o3d.t.geometry.PointCloud.from_legacy(
                    target_legacy, device=self.device
                )

                # 確保法向量
                if not source_legacy.has_normals():
                    source_t.estimate_normals(max_nn=30, radius=self.voxel_size * 2)
                if not target_legacy.has_normals():
                    target_t.estimate_normals(max_nn=30, radius=self.voxel_size * 2)

                # 設定參數
                voxel_sizes = o3d.utility.DoubleVector(
                    [self.voxel_size * 10, self.voxel_size * 5, self.voxel_size]
                )
                max_distances = o3d.utility.DoubleVector(
                    [v * 2.0 for v in voxel_sizes]
                )  # 稍微加大搜索範圍

                # 每個尺度的迭代次數
                criteria_list = [
                    o3d.t.pipelines.registration.ICPConvergenceCriteria(
                        relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=50
                    ),
                    o3d.t.pipelines.registration.ICPConvergenceCriteria(
                        relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=30
                    ),
                    o3d.t.pipelines.registration.ICPConvergenceCriteria(
                        relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=14
                    ),
                ]

                current_transform = o3d.core.Tensor(
                    np.eye(4), dtype=o3d.core.float64, device=self.device
                )

                # 使用 Colored ICP 估計器
                estimation = (
                    o3d.t.pipelines.registration.TransformationEstimationForColoredICP()
                )

                result = o3d.t.pipelines.registration.multi_scale_icp(
                    source_t,
                    target_t,
                    voxel_sizes,
                    criteria_list,
                    max_distances,
                    current_transform,
                    estimation,
                )

                return (
                    result.transformation.cpu().numpy(),
                    result.inlier_rmse,
                    result.fitness,
                )

            except Exception as e:
                print(f"GPU ICP Failed: {e}. Switching to CPU for this pair.")
                # 若 GPU 失敗，繼續往下走 CPU 邏輯

        # -------------------------------------------------------------------------
        # 2. CPU 模式 (Legacy API) - 穩定性增強版
        # -------------------------------------------------------------------------

        # 初始位置
        current_transformation = np.identity(4)

        # --- [關鍵新增] 階段 A: 幾何配準 (Geometric ICP) ---
        # 先用 Point-to-Plane 把形狀對齊，這步比較粗魯但很穩，可以防止 Colored ICP 找不到點
        # 我們使用較大的半徑 (voxel * 15) 來抓取大範圍的移動

        # 為了加速，先降採樣
        source_coarse = source_legacy.voxel_down_sample(self.voxel_size * 5)
        target_coarse = target_legacy.voxel_down_sample(self.voxel_size * 5)

        # 估計法向量 (幾何配準必須)
        radius_normal = self.voxel_size * 10
        source_coarse.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
        )
        target_coarse.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
        )

        try:
            # 執行幾何 ICP (Point-to-Plane)
            # max_correspondence_distance 設大一點 (例如 5cm) 以容忍位移
            geometric_radius = self.voxel_size * 20

            reg_geo = o3d.pipelines.registration.registration_icp(
                source_coarse,
                target_coarse,
                geometric_radius,
                current_transformation,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
            )
            current_transformation = reg_geo.transformation
        except RuntimeError:
            print("Warning: Geometric ICP failed, trying identity...")

        # --- 階段 B: 彩色配準 (Multi-Scale Colored ICP) ---
        # 使用幾何配準的結果作為起點，開始精細調整

        voxel_radius = [self.voxel_size * 5, self.voxel_size]  # 只做兩層就好，節省時間
        max_iter = [50, 30]
        final_rmse = 0.0
        final_fitness = 0.0

        for scale in range(2):
            iter = max_iter[scale]
            radius = voxel_radius[scale]

            source_down = source_legacy.voxel_down_sample(radius)
            target_down = target_legacy.voxel_down_sample(radius)

            # Colored ICP 需要法向量
            source_down.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30)
            )
            target_down.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30)
            )

            try:
                result_icp = o3d.pipelines.registration.registration_colored_icp(
                    source_down,
                    target_down,
                    radius * 1.5,  # 搜尋半徑
                    current_transformation,
                    o3d.pipelines.registration.TransformationEstimationForColoredICP(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(
                        relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=iter
                    ),
                )
                current_transformation = result_icp.transformation
                final_rmse = result_icp.inlier_rmse
                final_fitness = result_icp.fitness
            except RuntimeError:
                # 如果這層失敗了，就保留上一層的結果，不要崩潰
                print(f"Warning: Colored ICP failed at scale {radius}. Skipping.")
                pass

        return current_transformation, final_rmse, final_fitness

    def _show_side_by_side(self, img1, img2, title="Feature Comparison"):
        """
        Helper to stack two images horizontally and wait for SPACE.
        """
        if img1 is None or img2 is None:
            return

        # Resize img2 to match img1 height if necessary (rare but safe)
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        if h1 != h2:
            scale = h1 / h2
            new_w = int(w2 * scale)
            img2 = cv2.resize(img2, (new_w, h1))

        # Horizontal stack (Side by Side)
        combined = np.hstack((img1, img2))

        # Resize for display if too big
        scale_percent = 50
        width = int(combined.shape[1] * scale_percent / 100)
        height = int(combined.shape[0] * scale_percent / 100)
        resized = cv2.resize(combined, (width, height), interpolation=cv2.INTER_AREA)

        print(f"  > [Visualizer] {title}. Press 'SPACE' to continue...")
        while True:
            cv2.imshow(title, resized)
            key = cv2.waitKey(10)
            if key == 32:  # SPACE key
                break
        cv2.destroyWindow(title)

    def execute_global_registration(self, source_loader, target_loader, params):
        """
        Performs Global Registration (RANSAC) based on the selected method.
        This implements the Coarse Registration step described in[cite: 42].

        Args:
            source_loader, target_loader: Data_Loader instances containing RGB, Depth, and Intrinsics.
            method: 'SIFT', 'ORB', 'FPFH', or 'auto' (Hybrid).
            params (dict): Dictionary containing config parameters:
                           method, ransac_thresh, max_iter, confidence, fpfh_rad_norm, fpfh_rad_feat
        Returns:
            Transformation Matrix (4x4)
        """
        method = params["method"]
        do_vis = params.get("visualize_feats", False)

        # --- Strategy: Hybrid 'auto' ---
        # As suggested in[cite: 40], we combine visual and geometry features.
        if method == "auto":
            # 1. Try SIFT first (Visual features are usually more distinctive)
            trans, fitness = self._run_ransac_visual(
                source_loader,
                target_loader,
                "SIFT",
                params,
                do_vis,
            )

            # If fitness is good enough, return immediately
            if fitness > params["min_allowed_fitness"]:
                print(f"[Auto] SIFT successful (Fitness: {fitness:.3f})")
                return trans

            # 2. If SIFT fails (low fitness), fallback to FPFH (Geometry)
            print(
                f"[Auto] SIFT fitness low ({fitness:.3f}). Fallback to FPFH (Geometry)..."
            )
            trans, fitness = self._run_ransac_geometry(
                source_loader,
                target_loader,
                params,
            )
            print(f"[Auto] FPFH Result (Fitness: {fitness:.3f})")
            return trans

        elif method == "SIFT":
            trans, _ = self._run_ransac_visual(
                source_loader, target_loader, "SIFT", params, do_vis
            )
            return trans

        elif method == "ORB":
            trans, _ = self._run_ransac_visual(
                source_loader, target_loader, "ORB", params, do_vis
            )
            return trans

        elif method == "FPFH":
            trans, _ = self._run_ransac_geometry(source_loader, target_loader, params)
            return trans

        return np.identity(4)

    def _run_ransac_visual(self, src_ldr, tgt_ldr, algo, p, visualize=False):
        # Extract Features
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

        if visualize:
            self._show_side_by_side(
                src_img, tgt_img, f"{algo} Detected: Left(Src) vs Right(Tgt)"
            )

        # Run RANSAC using Config Parameters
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
            # [Cite 254, 680]: High iteration count for robustness
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(
                p["max_iter"], p["confidence"]
            ),
        )
        return result.transformation, result.fitness

    def _run_ransac_geometry(self, src_ldr, tgt_ldr, p):
        # Get Points & Downsample
        src_pts, _ = src_ldr.get_valid_point_clouds()
        tgt_pts, _ = tgt_ldr.get_valid_point_clouds()
        src_pcd = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(src_pts)
        ).voxel_down_sample(self.voxel_size)
        tgt_pcd = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(tgt_pts)
        ).voxel_down_sample(self.voxel_size)

        # Compute FPFH using Config Radii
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

    def optimize_pose_graph(self, pcds, fitness_threshold):
        pose_graph = o3d.pipelines.registration.PoseGraph()
        odometry = np.identity(4)
        # 第一個點雲 (第 0 幀) 永遠加入
        pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))

        print(
            f"Running Registration (GPU={self.use_gpu}, Threshold={fitness_threshold})..."
        )

        # last_pcd_idx: 原始 pcds 列表中的索引
        # last_node_idx: pose_graph.nodes 列表中的索引 (目前只有一個 node，所以 index 是 0)
        accepted_indices = [0]  # 第 0 幀永遠會被接受
        last_pcd_idx = 0
        last_node_idx = 0

        for i in tqdm(range(len(pcds) - 1), desc="Registration"):
            source = pcds[i + 1]
            target = pcds[last_pcd_idx]  # 與上一個「成功接受」的點雲配準

            transformation, final_rmse, final_fitness = self.pairwise_registration(
                source, target
            )

            if final_fitness < fitness_threshold:
                # 這裡不更新 last_pcd_idx，下一輪迴圈會讓 i+2 繼續跟舊的 target 比對
                continue

            # 配準成功
            print(
                f"Frame {i+1} -> {last_pcd_idx} | Fitness: {final_fitness:.3f} | RMSE: {final_rmse:.3f}"
            )

            # 更新 Odometry: 基於 Pose Graph 中上一個有效節點的 Pose
            odometry = np.dot(pose_graph.nodes[last_node_idx].pose, transformation)
            pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))

            # 計算資訊矩陣
            information_matrix = (
                o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                    source, target, self.voxel_size * 1.5, transformation
                )
            )

            # 建立邊：連接新節點與上一個節點
            current_node_idx = len(pose_graph.nodes) - 1
            pose_graph.edges.append(
                o3d.pipelines.registration.PoseGraphEdge(
                    current_node_idx,
                    last_node_idx,
                    transformation,
                    information_matrix,
                    uncertain=False,
                )
            )

            # --- 重要更新 ---
            last_pcd_idx = i + 1  # 更新原始點雲索引
            last_node_idx = current_node_idx  # 更新 Pose Graph 節點索引
            accepted_indices.append(last_pcd_idx)  # 記錄這幀被成功加入

        print("Optimizing Pose Graph...")
        option = o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=self.voxel_size * 1.5,
            edge_prune_threshold=0.25,
            reference_node=0,
        )

        o3d.pipelines.registration.global_optimization(
            pose_graph,
            o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
            o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
            option,
        )

        return pose_graph, accepted_indices
