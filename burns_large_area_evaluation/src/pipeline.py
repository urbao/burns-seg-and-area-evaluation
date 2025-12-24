import open3d as o3d
import os
import glob
from tqdm import tqdm
import numpy as np
import trimesh

### our modules
from src import data_loader, utils, registration, tsdf_fusion, preprocessing


class ReconstructionPipeline:
    def __init__(self, config):
        """
        Init the pipeline object, and pass the config
        """
        self.cfg = config
        self.loaders = []
        self.pcds = []  # Downsampling point clouds
        self.pose_graph = None
        self.final_mesh = None
        self.accepted_indices = None

        self.use_gpu = self.cfg.check_gpu()

    def load_data(self):
        """Step 1: load the necessary data"""
        valid_dirs = sorted(
            [
                d
                for d in glob.glob(os.path.join(self.cfg.ROOT_FOLDER, "*"))
                if os.path.isdir(d)
            ]
        )
        print(f"Found {len(valid_dirs)} frames. Loading...")
        print(f"[Info] Bilateral filter: {self.cfg.BILATERAL_FILTER}")
        print(
            f"[Info] Centroid distance outliers filter: {self.cfg.CENTROID_DIST_OUTLIERS_FILTER}"
        )
        print(
            f"[Info] Statistical outliers filter: {self.cfg.STATISTICAL_OUTLIERS_FILTER}"
        )
        print(f"[Info] Radius outliers filter: {self.cfg.RADIUS_OUTLIERS_FILTER}")
        print(f"[Info] DBScan outliers filter: {self.cfg.DBSCAN_OUTLIERS_FILTER}")

        for dirpath in tqdm(valid_dirs):
            try:
                loader = data_loader.Data_Loader(
                    os.path.join(dirpath, "Depth_Mask.png"),
                    os.path.join(dirpath, "depth.raw"),
                    os.path.join(dirpath, "metaData.json"),
                    os.path.join(dirpath, "color.jpg"),
                    masked_only=self.cfg.MASKED_ONLY,
                    bilateral_filter_depth_data=self.cfg.BILATERAL_FILTER,
                )
                self.loaders.append(loader)

                ### Built the point cloud for further registration
                points, colors = loader.get_valid_point_clouds()
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(points)
                pcd.colors = o3d.utility.Vector3dVector(colors)

                ### Call the preprocessing.py defined functions to pre-process the point clouds
                if self.cfg.CENTROID_DIST_OUTLIERS_FILTER:
                    pcd = preprocessing.centroid_distance_outliers_filter(
                        pcd, percentile=95
                    )

                if self.cfg.STATISTICAL_OUTLIERS_FILTER:
                    pcd = preprocessing.statistical_outliers_filter(
                        pcd, k=50, std_ratio=1.0
                    )

                if self.cfg.RADIUS_OUTLIERS_FILTER:
                    pcd = preprocessing.radius_outliers_filter(
                        pcd, nb_points=16, radius=0.05
                    )

                if self.cfg.DBSCAN_OUTLIERS_FILTER:
                    pcd = preprocessing.DBSCAN_outliers_filter(
                        pcd, eps=0.02, min_points=10
                    )

                pcd = preprocessing.voxel_downsampling(pcd, self.cfg.VOXEL_SIZE)
                self.pcds.append(pcd)

            except Exception as e:
                print(f"Error loading {dirpath}: {e}")

        if len(self.pcds) < 2:
            raise ValueError("Not enough frames to reconstruct.")

    def run_registration(self):
        """Step 2: Point Cloud Registration"""
        print("Starting Registration...")
        ### Call the registration function to do the point cloud registration
        ### Coarse-to-fine strategy
        ### 1. Geometric ICP (Point-to-Plane)
        ### 2. Colored ICP (Finerune purpose)
        reg_solver = registration.PointCloudRegistration(
            voxel_size=self.cfg.VOXEL_SIZE, use_gpu=self.use_gpu
        )
        self.pose_graph, self.accepted_indices = reg_solver.optimize_pose_graph(
            self.pcds, self.cfg.MIN_ALLOWED_FITNESS
        )

        ### Visualize or save the camera trajectory based on the user's preference
        intrinsic = self.loaders[0].get_open3d_intrinsic()

        if self.cfg.VISUALIZE_CAM_TRAJECTORY:
            utils.visualize_camera_trajectory(self.pose_graph, self.pcds, intrinsic)

        if self.cfg.SAVE_CAM_TRAJECTORY_VIDEO:
            vid_path = os.path.join(self.cfg.ROOT_FOLDER, "cam_trajectory.mp4")
            utils.save_reconstruction_video(
                self.pose_graph, self.pcds, intrinsic, vid_path
            )

    def run_fusion(self):
        """Step 3: Implement the TSDF Fusion"""
        print(f"Starting Fusion (GPU={self.use_gpu})...")
        #### The tsdf_solver will basically automatically decide to use either CPU or GPU version of TSDF Fusion
        tsdf_solver = tsdf_fusion.TSDFFusion(
            voxel_size=self.cfg.VOXEL_SIZE,
            sdf_trunc=self.cfg.SDF_TRUNC,
            use_gpu=self.use_gpu,
        )

        intrinsic = self.loaders[0].get_open3d_intrinsic()

        ### Iterate each camera pose, and for that position, rendering the depth and color image into the
        ### TSDF Volume based on the intrinsic and extrinsic
        for node_idx, pcd_idx in enumerate(
            tqdm(self.accepted_indices, desc="Integrating Mesh")
        ):
            # node_idx 對應 pose_graph 裡的節點
            # pcd_idx 對應 loaders 裡的原始資料
            loader = self.loaders[pcd_idx]
            extrinsic = self.pose_graph.nodes[node_idx].pose

            depth_img = loader.get_depth_image_o3d()
            color_img = loader.get_color_image_o3d()

            tsdf_solver.integrate(
                depth_img, color_img, intrinsic, extrinsic, depth_scale=1.0
            )

        self.final_mesh = tsdf_solver.extract_mesh()

    def export_results(self):
        """Step 4: Export and visualize the results"""
        if self.final_mesh is None:
            print("No mesh to export.")
            return

        # Convert the final mesh to Trimesh format
        vertices = np.asarray(self.final_mesh.vertices)
        triangles = np.asarray(self.final_mesh.triangles)
        vertex_colors = np.asarray(self.final_mesh.vertex_colors)

        mesh_export = trimesh.Trimesh(
            vertices=vertices,
            faces=triangles,
            vertex_colors=vertex_colors,
            process=False,
        )

        ### Postprocess based on the user's preference
        if self.cfg.RM_DUPLICATES_AND_DEGENERATE_FACES:
            print("Removing duplicates and deregenerating faces...")
            mesh_export.process()
        if self.cfg.APPLY_LAPLACIAN_FILTER:
            print("Applying Laplacian Filter...")
            trimesh.smoothing.filter_laplacian(
                mesh_export, iterations=3, volume_constraint=False
            )
        if self.cfg.VISUALIZE_MESH_RESULT:
            utils.visualize_mesh(mesh_export, "Result")

        ### Save the reconstructed result
        output_obj_path = os.path.join(self.cfg.ROOT_FOLDER, "final_mesh.obj")
        output_glb_path = os.path.join(self.cfg.ROOT_FOLDER, "final_mesh.glb")
        utils.export_mesh_as_obj(mesh_export, output_obj_path)
        utils.export_mesh_as_glb(mesh_export, output_glb_path)

        area = utils.compute_surface_area(mesh_export)
        print(f"Done! Saved to {output_obj_path}")
        print(f"Total Surface Area: {area:.2f} cm²")

    def run_all(self):
        """Execute all the steps"""
        self.load_data()
        self.run_registration()
        self.run_fusion()
        self.export_results()
