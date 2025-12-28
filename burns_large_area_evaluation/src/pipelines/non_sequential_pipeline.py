import open3d as o3d
from tqdm import tqdm
import numpy as np
import copy

from src.pipelines.base_pipeline import BasePipeline
from src import utils
from src.registration.global_registration import GlobalRegistration
from src.registration.pairwise_registration import PairwiseRegistration


# inherit from the basePipeline, and this class will handle those input data are not in a sequential sequence.
#                                                                                                                  |-> TSDF fusion -> Marching Cubes (mesh generation)
# point cloud -> SIFT/ORB(2D) or FPFH(3D) for keypoint detection-> RANSAC(Coarse alignment) -> ICP(Fine alignment)-|
#                                                                                                                  |-> Poisson Surface Reconstruction (mesh generation)
class NonSequentialPipeline(BasePipeline):
    def __init__(self, config):
        super().__init__(config)

    def run_registration(self):
        print(
            f"Starting Global Registration (Method: {self.cfg.Registration.FEATURE_EXTRACT})..."
        )

        # params for the global registration, including the keypoint detect method and some related params
        reg_params = {
            "method": self.cfg.Registration.FEATURE_EXTRACT,
            "ransac_thresh": self.cfg.Registration.Ransac.DISTANCE_THRESHOLD,
            "ransac_fitness_limit": self.cfg.General.RANSAC_FITNESS_LIMIT,
            "visualize_feats": self.cfg.Visualization.VISUALIZE_FEATURE_EXTRACTION,
            "max_iter": self.cfg.Registration.Ransac.MAX_ITER,
            "confidence": self.cfg.Registration.Ransac.CONFIDENCE,
            "fpfh_rad_norm": self.cfg.Registration.Fpfh.RADIUS_NORMAL,
            "fpfh_rad_feat": self.cfg.Registration.Fpfh.RADIUS_FEATURE,
        }

        # define the registration class
        global_reg = GlobalRegistration(voxel_size=self.cfg.General.VOXEL_SIZE)
        pairwise_reg = PairwiseRegistration(
            voxel_size=self.cfg.General.VOXEL_SIZE, use_gpu=self.use_gpu
        )

        # pose graph is used to record the camera pose in each frames
        self.pose_graph = o3d.pipelines.registration.PoseGraph()
        self.pose_graph.nodes.append(
            o3d.pipelines.registration.PoseGraphNode(np.identity(4))
        )

        self.accepted_indices = [0]
        last_pcd_idx = 0
        last_node_idx = 0

        for i in tqdm(range(len(self.loaders) - 1), desc="Global Registration"):
            source_loader = self.loaders[i + 1]
            target_loader = self.loaders[last_pcd_idx]

            # run the global registration (Coarse alignment)
            T_ransac = global_reg.execute(
                source_loader,
                target_loader,
                params=reg_params,
            )

            source_pcd = self.pcds[i + 1]
            target_pcd = self.pcds[last_pcd_idx]

            source_temp = copy.deepcopy(source_pcd).transform(T_ransac)

            # run the pairwise registration (Fine alignment)
            T_icp_refine, rmse, fitness = pairwise_reg.register(source_temp, target_pcd)

            # decide if the frame is successfully fitted to the frames or not
            if fitness < self.cfg.General.ICP_FITNESS_LIMIT:
                tqdm.write(
                    f"[Warning] Frame {i+1} registration to {last_pcd_idx} failed (Fitness: {fitness:.3f})"
                )
                continue

            final_transform = np.dot(T_icp_refine, T_ransac)
            tqdm.write(
                f"\bFrame {i+1}->{last_pcd_idx} | Fitness: {fitness:.3f} | RMSE: {rmse:.3f}"
            )

            odometry = np.dot(
                self.pose_graph.nodes[last_node_idx].pose, final_transform
            )

            current_node_idx = len(self.pose_graph.nodes)
            self.pose_graph.nodes.append(
                o3d.pipelines.registration.PoseGraphNode(odometry)
            )

            # get the information matrix (used to evaluate the two frames perform a good stiching or not)
            # the info mat will be used later in the global optimization process
            info_mat = (
                o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                    source_pcd,
                    target_pcd,
                    self.cfg.General.VOXEL_SIZE * 1.5,
                    final_transform,
                )
            )

            edge = o3d.pipelines.registration.PoseGraphEdge(
                current_node_idx,
                last_node_idx,
                final_transform,
                info_mat,
                uncertain=False,
            )
            # record the frame as accepted_indices and update the pose_graph edge
            self.pose_graph.edges.append(edge)

            self.accepted_indices.append(i + 1)
            last_pcd_idx = i + 1
            last_node_idx = current_node_idx

        # run the global optimization
        print("Optimizing Pose Graph...")
        option = o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=self.cfg.General.VOXEL_SIZE
            * 1.5,  # param used to check if edge is proper or not
            edge_prune_threshold=0.25,  # params if the edge has too large residual because it's treated as an outlier
            reference_node=0,  # refernece node is set to the first frame's node
        )
        o3d.pipelines.registration.global_optimization(
            self.pose_graph,
            o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),  # LevenbergMarquardt solves the NLLS problems using iteration to minimize the pose graph's edge error
            o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),  # ConvergenceCriteria tells the LavenbergMarquardt when to stops (either small error, or max iterations reached)
            option,
        )

        # show the camera trajectory (user can check if the camera pose is correctly estimated)
        if self.cfg.Visualization.VISUALIZE_CAM_TRAJECTORY:
            intrinsic = self.loaders[0].get_open3d_intrinsic()
            utils.visualize_camera_trajectory(
                self.pose_graph,
                self.pcds,
                intrinsic,
                step=self.cfg.Visualization.CAM_TRAJECTORY_STEP,
            )

    # run the fusion based on user's preference
    def run_fusion(self):
        if self.cfg.Reconstruction.METHOD == "TSDF":
            from src.strategies.tsdf_strategy import TSDFStrategy

            strategy = TSDFStrategy()
        elif self.cfg.Reconstruction.METHOD == "Poisson":
            from src.strategies.poisson_strategy import PoissonStrategy

            strategy = PoissonStrategy()
        else:
            raise ValueError(
                f"Unknown reconstruction method: {self.cfg.Reconstruction.METHOD}"
            )

        strategy.run(self)
