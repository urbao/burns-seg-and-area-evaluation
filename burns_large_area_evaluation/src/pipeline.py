import open3d as o3d
import os
import glob
from tqdm import tqdm
import numpy as np
import trimesh
import copy

### our modules
from src import data_loader, utils, registration, tsdf_fusion, preprocessing


class ReconstructionPipelineContinousMode:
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


class ReconstructionPipelineNonContinousMode:
    """
    Implements the Robust 3D Reconstruction pipeline for non-continuous (wide-baseline) data.
    Based on Wang et al. (2014).

    Steps:
    1. Feature Extraction (Hybrid SIFT/FPFH) [cite: 7, 40]
    2. Coarse Registration (RANSAC) [cite: 42, 176]
    3. Fine Alignment (ICP + Global Optimization) [cite: 114, 308]
    4. Mesh Generation (TSDF Fusion) [cite: 117]
    """

    def __init__(self, config):
        self.cfg = config
        self.loaders = []
        self.pcds = []
        self.pose_graph = None
        self.final_mesh = None
        self.accepted_indices = None
        self.use_gpu = self.cfg.check_gpu()

    def load_data(self):
        """Step 1: Load Data & Preprocessing"""
        # Reuse the logic from ContinousMode or create a shared base class
        valid_dirs = sorted(
            [
                d
                for d in glob.glob(os.path.join(self.cfg.ROOT_FOLDER, "*"))
                if os.path.isdir(d)
            ]
        )
        print(f"Found {len(valid_dirs)} frames for Non-Continuous Reconstruction.")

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

                # Create PCD for visualization and fusion later
                points, colors = loader.get_valid_point_clouds()
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(points)
                pcd.colors = o3d.utility.Vector3dVector(colors)
                # Downsample for storage efficiency
                pcd = preprocessing.voxel_downsampling(pcd, self.cfg.VOXEL_SIZE)
                self.pcds.append(pcd)

            except Exception as e:
                print(f"Error loading {dirpath}: {e}")

        if len(self.pcds) < 2:
            raise ValueError("Not enough frames.")

    def run_global_registration(self):
        """
        Step 2 & 3: Global Registration (Coarse RANSAC -> Fine ICP).
        This replaces the simple Odometry approach in Continuous Mode.
        """
        print(f"Starting Global Registration (Method: {self.cfg.FEATURE_EXTRACT})...")
        # Define the parameter dictionary from Config
        reg_params = {
            "method": self.cfg.FEATURE_EXTRACT,
            "ransac_thresh": self.cfg.RANSAC_DISTANCE_THRESHOLD,
            "min_allowed_fitness": self.cfg.MIN_ALLOWED_FITNESS,
            "visualize_feats": self.cfg.VISUALIZE_FEATURE_EXTRACTION,
            "max_iter": self.cfg.RANSAC_MAX_ITER,
            "confidence": self.cfg.RANSAC_CONFIDENCE,
            "fpfh_rad_norm": self.cfg.FPFH_RADIUS_NORMAL,
            "fpfh_rad_feat": self.cfg.FPFH_RADIUS_FEATURE,
        }

        reg_solver = registration.PointCloudRegistration(
            voxel_size=self.cfg.VOXEL_SIZE, use_gpu=self.use_gpu
        )

        self.pose_graph = o3d.pipelines.registration.PoseGraph()
        odometry = np.identity(4)
        self.pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))

        self.accepted_indices = [0]

        # Iterate through frames using Sequential Matching with RANSAC
        # (For non-continuous, we might assume wide baseline between i and i-1)
        for i in tqdm(range(len(self.loaders) - 1), desc="Global Registration"):
            source_loader = self.loaders[i + 1]
            target_loader = self.loaders[i]  # Match with previous frame

            # A. Coarse Registration (RANSAC) [cite: 176]
            # This calculates T_init without assuming identity
            T_ransac = reg_solver.execute_global_registration(
                source_loader,
                target_loader,
                params=reg_params,
            )

            # B. Fine Alignment (ICP) [cite: 114]
            # Use T_ransac as initial guess for ICP
            source_pcd = self.pcds[i + 1]
            target_pcd = self.pcds[i]

            # Temporarily transform source for ICP
            # Note: pairwise_registration expects 'initial_guess' usually,
            # but your existing function does it internally from Identity.
            # We need to manually apply T_ransac before calling standard ICP, or modify registration.py.
            # Here we act as if source is already at T_ransac:
            source_temp = copy.deepcopy(source_pcd).transform(T_ransac)

            T_icp_refine, rmse, fitness = reg_solver.pairwise_registration(
                source_temp, target_pcd
            )

            # Combined Transformation: T_final = T_icp * T_ransac
            final_transform = np.dot(T_icp_refine, T_ransac)

            print(f"Frame {i+1}->{i} | Fitness: {fitness:.3f}")

            if fitness >= self.cfg.MIN_ALLOWED_FITNESS:
                odometry = np.dot(odometry, final_transform)
                self.pose_graph.nodes.append(
                    o3d.pipelines.registration.PoseGraphNode(odometry)
                )

                info_mat = (
                    o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                        source_pcd,
                        target_pcd,
                        self.cfg.VOXEL_SIZE * 1.5,
                        final_transform,
                    )
                )

                edge = o3d.pipelines.registration.PoseGraphEdge(
                    i + 1, i, final_transform, info_mat, uncertain=False
                )
                self.pose_graph.edges.append(edge)
                self.accepted_indices.append(i + 1)
            else:
                print(
                    f"[Warning] Frame {i+1} registration failed (Fitness: {fitness:.3f})"
                )
                # Handle failure (e.g., skip frame or try matching with older frames - Loop Closure)
                # For simplicity here, we just append Identity (lost tracking) or skip
                # Appending Identity to keep indices aligned, but marking uncertain
                self.pose_graph.nodes.append(
                    o3d.pipelines.registration.PoseGraphNode(odometry)
                )

        # C. Global Optimization [cite: 41]
        print("Optimizing Pose Graph...")
        option = o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=self.cfg.VOXEL_SIZE * 1.5,
            edge_prune_threshold=0.25,
            reference_node=0,
        )
        o3d.pipelines.registration.global_optimization(
            self.pose_graph,
            o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
            o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
            option,
        )

        # Visualize Trajectory
        if self.cfg.VISUALIZE_CAM_TRAJECTORY:
            intrinsic = self.loaders[0].get_open3d_intrinsic()
            utils.visualize_camera_trajectory(self.pose_graph, self.pcds, intrinsic)

    def _debug_visualize_aligned_pcds(self):
        print("DEBUG: Visualizing Aligned Point Clouds...")
        combined_pcd = o3d.geometry.PointCloud()

        # 把所有配準好的點雲疊加在一起
        for node_idx, pcd_idx in enumerate(self.accepted_indices):
            # 複製一份點雲
            pcd = copy.deepcopy(self.pcds[pcd_idx])
            # 應用 Pose Graph 算出來的位姿
            pose = self.pose_graph.nodes[node_idx].pose
            pcd.transform(pose)
            combined_pcd += pcd

        # 加上座標軸 (Size 0.1m)
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.1, origin=[0, 0, 0]
        )

        o3d.visualization.draw_geometries(
            [combined_pcd, axes],
            window_name="Debug: Aligned Point Clouds (Is scale correct?)",
        )

    def run_fusion(self):
        """
        Step 4: Mesh Generation.
        Supports switching between TSDF Fusion and Poisson Reconstruction.
        """
        # self._debug_visualize_aligned_pcds()
        if self.cfg.RECONSTRUCTION_METHOD == "TSDF":
            self._run_tsdf_fusion()
        elif self.cfg.RECONSTRUCTION_METHOD == "Poisson":
            self._run_poisson_reconstruction()
        else:
            print(
                f"[Error] Unknown reconstruction method: {self.cfg.RECONSTRUCTION_METHOD}"
            )

    def _run_tsdf_fusion(self):
        """Original TSDF Fusion Logic"""
        print(f"Starting TSDF Fusion (GPU={self.use_gpu})...")
        tsdf_solver = tsdf_fusion.TSDFFusion(
            voxel_size=self.cfg.VOXEL_SIZE,
            sdf_trunc=self.cfg.SDF_TRUNC,
            use_gpu=self.use_gpu,
        )
        intrinsic = self.loaders[0].get_open3d_intrinsic()

        for node_idx, pcd_idx in enumerate(
            tqdm(self.accepted_indices, desc="Integrating TSDF")
        ):
            loader = self.loaders[pcd_idx]
            extrinsic = self.pose_graph.nodes[node_idx].pose
            depth_img = loader.get_depth_image_o3d()
            color_img = loader.get_color_image_o3d()
            tsdf_solver.integrate(
                depth_img, color_img, intrinsic, extrinsic, depth_scale=1.0
            )

        self.final_mesh = tsdf_solver.extract_mesh()

    def _run_poisson_reconstruction(self):
        """
        [NEW] Poisson Surface Reconstruction (PSR) Implementation
        1. Merge all aligned point clouds into one global cloud.
        2. Estimate normals (crucial for Poisson).
        3. Run Poisson reconstruction.
        4. Trim low-density artifacts (bubbles).
        """
        print("Starting Poisson Surface Reconstruction...")

        combined_pcd = o3d.geometry.PointCloud()

        # 1. Merge Point Clouds
        print("> Merging aligned point clouds...")
        for node_idx, pcd_idx in enumerate(
            tqdm(self.accepted_indices, desc="Merging PCDs")
        ):
            # Use the pre-loaded downsampled PCDs for efficiency
            # Or load dense PCDs from loader if you want maximum detail (but heavier)
            pcd = self.pcds[pcd_idx]

            # Apply the optimized pose
            pcd_transformed = copy.deepcopy(pcd)
            pcd_transformed.transform(self.pose_graph.nodes[node_idx].pose)

            combined_pcd += pcd_transformed

        # 2. Estimate Normals (Poisson requires good normals)
        print("> Estimating normals for global point cloud...")
        combined_pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=self.cfg.VOXEL_SIZE * 5, max_nn=30
            )
        )
        # Orient normals towards camera positions to avoid flipped faces (Optional but recommended)
        combined_pcd.orient_normals_consistent_tangent_plane(100)

        # 3. Run Poisson
        print(
            f"> Running Screened Poisson Reconstruction (Depth={self.cfg.POISSON_DEPTH})..."
        )
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            combined_pcd, depth=self.cfg.POISSON_DEPTH
        )

        # 4. Filter Low Densities (Remove "Bubbles")
        print("> Filtering low density vertices...")

        # check if the densities data exists
        if len(densities) == 0:
            print("[Warning] Poisson failed to generate densities.")
            self.final_mesh = mesh
            return

        vertices_to_remove = densities < np.quantile(
            densities, self.cfg.POISSON_MIN_DENSITY
        )
        mesh.remove_vertices_by_mask(vertices_to_remove)

        ### remove those unreferenced vertices due to the removal of mesh
        print("> Cleaning up isolated vertices...")
        mesh.remove_unreferenced_vertices()
        ### remove triangles with area=0 to make mesh cleaner
        mesh.remove_degenerate_triangles()
        print("> Filtering small floating components (Keep Largest)...")

        # 1. 計算所有連通的三角形區域 (Cluster connected triangles)
        # triangle_clusters: 每個三角形屬於哪個 cluster 的索引
        # cluster_n_triangles: 每個 cluster 有幾個三角形
        # cluster_area: 每個 cluster 的表面積 (Open3D 0.10+ 有這個，舊版可能沒有)
        with o3d.utility.VerbosityContextManager(
            o3d.utility.VerbosityLevel.Debug
        ) as cm:
            triangle_clusters, cluster_n_triangles, _ = (
                mesh.cluster_connected_triangles()
            )

        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)

        if len(cluster_n_triangles) > 0:
            # 2. 找出三角形數量最多的那個 cluster 的索引
            largest_cluster_idx = cluster_n_triangles.argmax()

            # 3. 建立遮罩：不屬於最大 cluster 的三角形都要刪除
            triangles_to_remove = triangle_clusters != largest_cluster_idx

            # 4. 執行刪除
            mesh.remove_triangles_by_mask(triangles_to_remove)
            mesh.remove_unreferenced_vertices()  # 再次清理刪除後留下的孤立點

            print(
                f"  > Removed {len(cluster_n_triangles) - 1} small floating artifacts."
            )
        self.final_mesh = mesh
        print("Poisson Reconstruction Done.")

    def export_results(self):
        """Export results (Same as Continuous)"""
        if self.final_mesh is None:
            print("[ERROR] No mesh to export")
            return

        # --- (Reuse export logic or call a utility function) ---
        # For brevity, reusing the exact same code block from Continuous Mode
        vertices = np.asarray(self.final_mesh.vertices)
        triangles = np.asarray(self.final_mesh.triangles)
        # --- check if the mesh is empty
        if len(vertices) == 0 or len(triangles) == 0:
            print("[Warning] Generated mesh is EMPTY (0 vertices or 0 faces)!")
            print(
                "Hint: Try increasing Config.VOXEL_SIZE or check registration results."
            )
            return
        vertex_colors = np.asarray(self.final_mesh.vertex_colors)
        mesh_export = trimesh.Trimesh(
            vertices=vertices,
            faces=triangles,
            vertex_colors=vertex_colors,
            process=False,
        )

        if self.cfg.RM_DUPLICATES_AND_DEGENERATE_FACES:
            mesh_export.process()
        if self.cfg.APPLY_LAPLACIAN_FILTER:
            trimesh.smoothing.filter_laplacian(mesh_export, iterations=3)
        if self.cfg.VISUALIZE_MESH_RESULT:
            utils.visualize_mesh(mesh_export, "Non-Continuous Result")

        output_obj = os.path.join(self.cfg.ROOT_FOLDER, "final_mesh_non_cont.obj")
        utils.export_mesh_as_obj(mesh_export, output_obj)
        print(f"Saved to {output_obj}")

    def run_all(self):
        self.load_data()
        self.run_global_registration()
        self.run_fusion()
        self.export_results()
