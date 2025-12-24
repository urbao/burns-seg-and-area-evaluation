import open3d as o3d
import numpy as np
from tqdm import tqdm


class PointCloudRegistration:
    def __init__(self, voxel_size=0.002, use_gpu=False):
        self.voxel_size = voxel_size
        self.use_gpu = use_gpu
        self.device = (
            o3d.core.Device("CUDA:0")
            if (use_gpu and o3d.core.cuda.is_available())
            else o3d.core.Device("CPU:0")
        )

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

    def optimize_pose_graph(self, pcds):
        # Pose Graph 優化本身運算量不大，統一在 CPU 執行以簡化代碼
        # 但 pairwise_registration 會根據設定使用 GPU
        pose_graph = o3d.pipelines.registration.PoseGraph()
        odometry = np.identity(4)
        pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))

        print(f"Running Registration (GPU={self.use_gpu})...")

        for i in tqdm(range(len(pcds) - 1), desc="Registration"):
            source = pcds[i + 1]
            target = pcds[i]

            transformation, final_rmse, final_fitness = self.pairwise_registration(
                source, target
            )
            print(f"final rmse: {final_rmse:.3f}")
            print(f"final fitness: {final_fitness:.3f}")

            odometry = np.dot(odometry, transformation)
            pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))

            information_matrix = (
                o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                    source, target, self.voxel_size * 1.5, transformation
                )
            )

            pose_graph.edges.append(
                o3d.pipelines.registration.PoseGraphEdge(
                    i + 1, i, transformation, information_matrix, uncertain=False
                )
            )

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

        return pose_graph
