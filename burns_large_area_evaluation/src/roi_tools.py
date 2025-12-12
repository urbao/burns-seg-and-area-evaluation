import open3d as o3d
import numpy as np
import os
from scipy.spatial import cKDTree
from typing import Optional


class ROITools:
    """
    Tool class for Region of Interest (ROI) selection on a 3D mesh.

    Supports modes:
      - 'SEED' (Connected-Component Region Growing)
      - 'FLATTEN' (2D cookie-cutter cropping)
      - '3D' (Standard spatial cropping)
    """

    def __init__(self, mesh_filepath: str, mode: str = "SEED"):
        """
        Initializes the ROITools instance.

        Args:
            mesh_filepath (str): Path to the 3D mesh file.
            mode (str): Selection mode ('SEED', 'FLATTEN', '3D').
        """
        if mode not in ["3D", "FLATTEN", "SEED"]:
            raise ValueError(
                f"Invalid mode: {mode}. Must be '3D', 'FLATTEN', or 'SEED'."
            )

        self.mesh_filepath = mesh_filepath
        self.mode = mode
        self.mesh: Optional[o3d.geometry.TriangleMesh] = (
            None  # Stores the repaired mesh
        )
        self.original_points: Optional[np.ndarray] = (
            None  # Stores the original (unflattened) vertex array
        )
        self.cropped_pcd: Optional[o3d.geometry.PointCloud] = (
            None  # Stores the point cloud selected interactively by the user
        )

        print(f"Initializing ROITools (Mode: {self.mode})")

    # --- Internal Method: Loading and Repairing ---
    def _load_and_repair_mesh(self):
        """Loads the mesh file and performs topological repair."""
        print(f"\n[Info] Loading mesh: {self.mesh_filepath}")
        mesh = o3d.io.read_triangle_mesh(self.mesh_filepath)
        if not mesh.has_vertices():
            raise FileNotFoundError(
                f"[Error] Failed to load mesh or mesh is empty: {self.mesh_filepath}"
            )

        # CRITICAL: Repair mesh connectivity, converting "triangle soup" to solid topology
        print("[Info] Repairing mesh connectivity (Welding vertices)...")
        mesh.remove_duplicated_vertices()
        mesh.remove_degenerate_triangles()
        # Merge close vertices to ensure topological coherence
        mesh = mesh.merge_close_vertices(0.0001)

        self.mesh = mesh
        self.original_points = np.asarray(mesh.vertices)

    # --- Internal Method: Prepare for Visualization ---
    def _prepare_for_visualization(self) -> o3d.geometry.PointCloud:
        """Prepares the point cloud (pcd) data for interactive selection based on the mode."""
        if self.mesh is None:
            raise RuntimeError(
                "Mesh has not been loaded. Call _load_and_repair_mesh first."
            )

        pcd = o3d.geometry.PointCloud()
        pcd.points = self.mesh.vertices
        if self.mesh.has_vertex_colors():
            pcd.colors = self.mesh.vertex_colors

        if self.mode == "FLATTEN":
            print("[Info] Flattening point cloud to XY plane (Z=0) for 2D cropping...")
            flat_points = self.original_points.copy()
            flat_points[:, 2] = 0  # Set Z coordinate to 0
            pcd.points = o3d.utility.Vector3dVector(flat_points)
            pcd = pcd.remove_duplicated_points()

        return pcd

    # --- Internal Method: Interactive Selection ---
    def _interactive_selection(self, pcd: o3d.geometry.PointCloud):
        """Opens the interactive window, guides the user, and loads the saved selection result."""
        default_crop_name = "cropped.ply"

        # Output instructions (Detailed instructions omitted here for brevity but kept in original context)
        print(f"--- MANUAL ROI ({self.mode} MODE) Instructions ---")

        # Open visualization window
        o3d.visualization.draw_geometries_with_editing(
            [pcd],
            window_name=f"Manual ROI ({self.mode}) - Select(K) -> Crop(C) -> SAVE(S)",
            width=1024,
            height=768,
        )

        # Load the selected point cloud
        print("\n[Info] Checking for saved selection file...")
        if not os.path.exists(default_crop_name):
            print(f"[Warning] '{default_crop_name}' not found immediately.")
            user_in = input(
                ">> Did you save the file? Press Enter to continue (or type filename): "
            ).strip()
            if user_in:
                default_crop_name = user_in

        if not os.path.exists(default_crop_name):
            raise FileNotFoundError("[Error] Selection file not found. Aborting.")

        self.cropped_pcd = o3d.io.read_point_cloud(default_crop_name)
        if not self.cropped_pcd.has_points():
            raise ValueError("[Error] Selection is empty.")

        # Remove the temporary Open3D file
        os.remove(default_crop_name)

    # --- Internal Method: SEED Mode Processing ---
    def _process_selection_seed(self) -> o3d.geometry.TriangleMesh:
        """Executes connected-component region growing based on the seed points."""
        if self.mesh is None or self.cropped_pcd is None:
            raise RuntimeError("Mesh or cropped points are missing.")

        print("[Info] Running Connected-Component Region Growing...")

        cropped_points = np.asarray(self.cropped_pcd.points)
        repaired_points = np.asarray(self.mesh.vertices)

        # 1. Map seed points to mesh vertices
        tree = cKDTree(repaired_points)
        # Query nearest vertex to selected points within a small distance
        distances, indices = tree.query(cropped_points, k=1, distance_upper_bound=1e-5)
        seed_vertex_indices = indices[distances != np.inf]

        if len(seed_vertex_indices) == 0:
            raise ValueError("[Error] User selection did not touch the mesh vertices.")

        # 2. Find connected components (Clusters) in the mesh
        triangle_clusters, num_clusters, _ = self.mesh.cluster_connected_triangles()
        triangle_clusters = np.asarray(triangle_clusters)

        # 3. Identify the Cluster IDs hit by the seed points
        triangles = np.asarray(self.mesh.triangles)
        is_seed_vertex = np.zeros(len(self.mesh.vertices), dtype=bool)
        is_seed_vertex[seed_vertex_indices] = True
        # Check if any vertex in a triangle is a seed vertex
        seed_triangle_mask = is_seed_vertex[triangles].any(axis=1)
        hit_cluster_ids = np.unique(triangle_clusters[seed_triangle_mask])

        if len(hit_cluster_ids) == 0:
            raise ValueError("[Error] Seeds didn't hit any triangles.")

        print(f"     Selection growing to include Cluster IDs: {hit_cluster_ids}")

        # 4. Filter the mesh: Keep all triangles belonging to the target Cluster IDs
        triangles_to_keep = np.isin(triangle_clusters, hit_cluster_ids)
        self.mesh.remove_triangles_by_mask(~triangles_to_keep)
        self.mesh.remove_unreferenced_vertices()

        return self.mesh

    # --- Internal Method: FLATTEN/3D Mode Processing ---
    # def _process_selection_spatial(self) -> o3d.geometry.TriangleMesh:
    #     """Executes spatial cropping based on distance, used for FLATTEN (2D) and 3D modes."""
    #     if (
    #         self.mesh is None
    #         or self.cropped_pcd is None
    #         or self.original_points is None
    #     ):
    #         raise RuntimeError("Mesh or cropped points are missing.")

    #     print(f"[Info] Mapping selection ({self.mode}) to original Mesh...")
    #     cropped_points = np.asarray(self.cropped_pcd.points)

    #     if self.mode == "FLATTEN":
    #         # Find neighboring points on the 2D projection plane
    #         flat_originals = self.original_points.copy()
    #         flat_originals[:, 2] = 0
    #         tree = cKDTree(flat_originals)
    #         # Use query_ball_point to find original points inside the 2D cropped polygon
    #         indices_list = tree.query_ball_point(cropped_points, r=1e-5)
    #         valid_indices = set()
    #         for idx_list in indices_list:
    #             valid_indices.update(idx_list)
    #         valid_indices = list(valid_indices)
    #     else:  # 3D Mode
    #         # Find original points inside the 3D cropped polygon
    #         tree = cKDTree(self.original_points)
    #         # Query nearest vertex to selected points within a small distance
    #         distances, indices = tree.query(
    #             cropped_points, k=1, distance_upper_bound=1e-6
    #         )
    #         valid_indices = indices[distances != np.inf]

    #     # Select the mesh by vertex index
    #     final_mesh = self.mesh.select_by_index(valid_indices)
    #     final_mesh.remove_degenerate_triangles()
    #     final_mesh.remove_unreferenced_vertices()

    #     return final_mesh

    # def _process_selection_spatial(self) -> o3d.geometry.TriangleMesh:
    #     """Executes spatial cropping based on distance, used for FLATTEN (2D) and 3D modes."""
    #     if (
    #         self.mesh is None
    #         or self.cropped_pcd is None
    #         or self.original_points is None
    #     ):
    #         raise RuntimeError("Mesh or cropped points are missing.")

    #     print(f"[Info] Mapping selection ({self.mode}) to original Mesh...")
    #     cropped_points = np.asarray(self.cropped_pcd.points)

    #     if self.mode == "FLATTEN":
    #         # Find neighboring points on the 2D projection plane
    #         flat_originals = self.original_points.copy()
    #         flat_originals[:, 2] = 0
    #         tree = cKDTree(flat_originals)
    #         # Use query_ball_point to find original points inside the 2D cropped polygon
    #         indices_list = tree.query_ball_point(cropped_points, r=1e-5)
    #         valid_indices = set()
    #         for idx_list in indices_list:
    #             valid_indices.update(idx_list)
    #         valid_indices = list(valid_indices)
    #     else:  # 3D Mode
    #         # Find original points inside the 3D cropped polygon
    #         tree = cKDTree(self.original_points)
    #         # Query nearest vertex to selected points within a small distance
    #         distances, indices = tree.query(
    #             cropped_points, k=1, distance_upper_bound=1e-6
    #         )
    #         valid_indices = indices[distances != np.inf]

    #     # Select the mesh by vertex index
    #     final_mesh = self.mesh.select_by_index(valid_indices)
    #     final_mesh.remove_degenerate_triangles()
    #     final_mesh.remove_unreferenced_vertices()

    #     return final_mesh

    def _process_selection_spatial(self) -> o3d.geometry.TriangleMesh:
        """執行基於空間距離的裁剪，適用於 FLATTEN (2D) 和 3D 模式。"""
        print(f"[Info] 映射選擇 ({self.mode}) 到原始網格...")
        cropped_points = np.asarray(self.cropped_pcd.points)

        # 1. 找出所有被選取的原始網格頂點的索引 (Indices to REMOVE)
        if self.mode == "FLATTEN":
            # 在 2D 投影平面上查找鄰近點
            flat_originals = self.original_points.copy()
            flat_originals[:, 2] = 0
            tree = cKDTree(flat_originals)
            # 使用 `query_ball_point` 找出在選取區域（cropped_points）附近的原始頂點
            indices_list = tree.query_ball_point(cropped_points, r=1e-5)

            indices_to_remove = set()
            for idx_list in indices_list:
                indices_to_remove.update(idx_list)
            indices_to_remove = list(indices_to_remove)

        else:  # 3D Mode
            # 在 3D 空間中查找裁剪多邊形內的原始點
            tree = cKDTree(self.original_points)
            # 使用 k=1 且極小的距離，來確定哪些原始頂點被包含在用戶選取的多邊形內
            distances, indices = tree.query(
                cropped_points, k=1, distance_upper_bound=1e-6
            )
            indices_to_remove = indices[distances != np.inf]

        # 2. 🚨 執行反向選擇：找出所有**不**在 `indices_to_remove` 中的索引 (Indices to KEEP)

        # 所有原始頂點的索引
        all_indices = np.arange(len(self.original_points))

        # 使用布林遮罩找出要保留的索引
        is_removed = np.zeros(len(self.original_points), dtype=bool)
        is_removed[indices_to_remove] = True

        # 找出不是被移除的點的索引
        indices_to_keep = all_indices[~is_removed]

        print(f"[Info] 共 {len(indices_to_remove)} 個頂點被選取並**移除**。")

        # 3. 根據頂點索引選擇網格（使用要保留的索引）
        final_mesh = self.mesh.select_by_index(indices_to_keep)
        final_mesh.remove_degenerate_triangles()
        final_mesh.remove_unreferenced_vertices()

        return final_mesh

    # --- Public Method: Execute ROI Pipeline ---
    def run_roi_process(self):
        """Executes the complete ROI selection, processing, and saving pipeline."""
        try:
            # 1. Load and repair the mesh
            self._load_and_repair_mesh()

            # 2. Prepare Point Cloud for visualization (pcd)
            pcd = self._prepare_for_visualization()

            # 3. Interactive selection and result loading
            self._interactive_selection(pcd)

            # 4. Process selection based on mode
            if self.mode == "SEED":
                final_mesh = self._process_selection_seed()
            else:
                final_mesh = self._process_selection_spatial()

            # 5. Visualize and save the result
            print(f"[Info] Final Mesh has {len(final_mesh.triangles)} triangles.")
            print("[Info] Visualizing Result...")
            o3d.visualization.draw_geometries(
                [final_mesh], window_name="Final Result", mesh_show_back_face=True
            )

            save_choice = input(">> Save this result? (y/n): ").strip().lower()
            if save_choice == "y":
                base, ext = os.path.splitext(self.mesh_filepath)
                new_path = f"{base}_roi_{self.mode.lower()}{ext}"
                o3d.io.write_triangle_mesh(new_path, final_mesh)
                print(f"[Success] Saved to: {new_path}")

        except (FileNotFoundError, ValueError, RuntimeError) as e:
            print(f"\n[Process Aborted] {e}")
        except Exception as e:
            print(f"\n[Critical Error] An unexpected error occurred: {e}")
