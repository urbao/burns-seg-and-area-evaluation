import os
from tqdm import tqdm
import numpy as np
import open3d as o3d

from src.pipelines.base_pipeline import BasePipeline
from src import utils, tsdf_fusion
from src.registration.pairwise_registration import PairwiseRegistration


# inherit from the basePipeline, and this class will handle those input data are in a sequential sequence.
# point cloud ->  geometric ICP -> colored ICP -> TSDF fusion -> Marching Cubes (mesh generation)
class SequentialPipeline(BasePipeline):
    def __init__(self, config):
        super().__init__(config)

    def run_registration(self):
        print("Starting Registration...")

        pose_graph = o3d.pipelines.registration.PoseGraph()
        odometry = np.identity(4)
        pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))

        print(f"Running Registration (GPU={self.use_gpu}...")

        accepted_indices = [0]
        last_pcd_idx = 0
        last_node_idx = 0

        """run the pairwise registration"""
        pairwise_reg = PairwiseRegistration(
            voxel_size=self.cfg.General.VOXEL_SIZE, use_gpu=self.use_gpu
        )

        for i in tqdm(range(len(self.pcds) - 1), desc="Registration"):
            source = self.pcds[i + 1]
            target = self.pcds[last_pcd_idx]

            transformation, final_rmse, final_fitness = pairwise_reg.register(
                source, target
            )

            if final_fitness < self.cfg.General.ICP_FITNESS_LIMIT:
                tqdm.write(
                    f"[Warning] Frame {i+1} registration failed (Fitness: {final_fitness:.3f})"
                )
                continue

            tqdm.write(
                f"Frame {i+1} -> {last_pcd_idx} | Fitness: {final_fitness:.3f} | RMSE: {final_rmse:.3f}"
            )

            odometry = np.dot(pose_graph.nodes[last_node_idx].pose, transformation)
            pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))

            information_matrix = (
                o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                    source,
                    target,
                    self.cfg.General.VOXEL_SIZE * 1.5,
                    transformation,
                )
            )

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

            last_pcd_idx = i + 1
            last_node_idx = current_node_idx
            accepted_indices.append(last_pcd_idx)

        """run the global optimization"""
        print("Optimizing Pose Graph...")
        option = o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=self.cfg.General.VOXEL_SIZE * 1.5,
            edge_prune_threshold=0.25,
            reference_node=0,
        )

        o3d.pipelines.registration.global_optimization(
            pose_graph,
            o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
            o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
            option,
        )

        self.pose_graph = pose_graph
        self.accepted_indices = accepted_indices

        intrinsic = self.loaders[0].get_open3d_intrinsic()

        if self.cfg.Visualization.VISUALIZE_CAM_TRAJECTORY:
            utils.visualize_camera_trajectory(
                self.pose_graph,
                self.pcds,
                intrinsic,
                step=self.cfg.Visualization.CAM_TRAJECTORY_STEP,
            )

        if self.cfg.Visualization.SAVE_CAM_TRAJECTORY_VIDEO:
            vid_path = os.path.join(self.cfg.ROOT_FOLDER, "cam_trajectory.mp4")
            utils.save_reconstruction_video(
                self.pose_graph, self.pcds, intrinsic, vid_path
            )

    # perform the TSDF fusion
    def run_fusion(self):
        print(f"Starting Fusion (GPU={self.use_gpu})...")
        tsdf_solver = tsdf_fusion.TSDFFusion(
            voxel_size=self.cfg.General.VOXEL_SIZE,
            sdf_trunc=self.cfg.General.SDF_TRUNC,
            use_gpu=self.use_gpu,
        )

        intrinsic = self.loaders[0].get_open3d_intrinsic()

        for node_idx, pcd_idx in enumerate(
            tqdm(self.accepted_indices, desc="Integrating Mesh")
        ):
            loader = self.loaders[pcd_idx]
            extrinsic = self.pose_graph.nodes[node_idx].pose

            depth_img = loader.get_depth_image_o3d()
            color_img = loader.get_color_image_o3d()

            tsdf_solver.integrate(
                depth_img, color_img, intrinsic, extrinsic, depth_scale=1.0
            )

        self.final_mesh = tsdf_solver.extract_mesh()
