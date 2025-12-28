import open3d as o3d
import numpy as np


class PairwiseRegistration:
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
                "[Warning] GPU requested but not available. Registration falling back to CPU."
            )
            self.use_gpu = False
            self.device = o3d.core.Device("CPU:0")

    def register(self, source_legacy, target_legacy):
        # use the open3d.t.pipelines.registration.xxx to do the coarse-to-fine multiscale geoemtry and color alignment
        if self.use_gpu:
            try:
                source_t = o3d.t.geometry.PointCloud.from_legacy(
                    source_legacy, device=self.device
                )
                target_t = o3d.t.geometry.PointCloud.from_legacy(
                    target_legacy, device=self.device
                )

                if not source_legacy.has_normals():
                    source_t.estimate_normals(max_nn=30, radius=self.voxel_size * 2)
                if not target_legacy.has_normals():
                    target_t.estimate_normals(max_nn=30, radius=self.voxel_size * 2)

                # coarse to fine: from 10*voxel_size to voxel_size
                voxel_sizes = o3d.utility.DoubleVector(
                    [self.voxel_size * 10, self.voxel_size * 5, self.voxel_size]
                )
                max_distances = o3d.utility.DoubleVector([v * 2.0 for v in voxel_sizes])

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

                # leverage both geomtry and color information for alignment
                estimation = (
                    o3d.t.pipelines.registration.TransformationEstimationForColoredICP()
                )

                # perform the multi-scale ICP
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

        ### CPU version: use the open3d.pipelines.registration.xxx for coarse-to-fine alignment, first geometric ICP, then colored ICP.
        current_transformation = np.identity(4)

        source_coarse = source_legacy.voxel_down_sample(self.voxel_size * 5)
        target_coarse = target_legacy.voxel_down_sample(self.voxel_size * 5)

        radius_normal = self.voxel_size * 10
        source_coarse.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
        )
        target_coarse.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
        )

        try:
            geometric_radius = self.voxel_size * 20

            # perform the geometric ICP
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

        # colored ICP params setup, iterate twice for different resolution
        voxel_radius = [self.voxel_size * 5, self.voxel_size]
        max_iter = [50, 30]
        final_rmse = 0.0
        final_fitness = 0.0

        for scale in range(2):
            iter = max_iter[scale]
            radius = voxel_radius[scale]

            source_down = source_legacy.voxel_down_sample(radius)
            target_down = target_legacy.voxel_down_sample(radius)

            source_down.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30)
            )
            target_down.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30)
            )

            try:
                # performs the colored ICP twice for finetune purpose
                result_icp = o3d.pipelines.registration.registration_colored_icp(
                    source_down,
                    target_down,
                    radius * 1.5,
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
                print(f"Warning: Colored ICP failed at scale {radius}. Skipping.")
                pass

        return current_transformation, final_rmse, final_fitness
