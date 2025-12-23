import open3d as o3d
import numpy as np
import os
from scipy.spatial import cKDTree
from typing import Optional

from src import utils


class ROITools:
    """
    Tool class for Region of Interest (ROI) selection on a 3D mesh.

    Supports modes:
      - 'FLATTEN' (2D cookie-cutter cropping)
      - '3D' (Standard spatial cropping)
    """

    def __init__(
        self, mesh_filepath: str, mode: str = "3D"
    ):  # 1. Default mode set to "3D"
        """
        Initializes the ROITools instance.

        Args:
            mesh_filepath (str): Path to the 3D mesh file.
            mode (str): Selection mode ('FLATTEN' or '3D').
        """
        if mode not in ["3D", "FLATTEN"]:  # 2. Removed SEED mode check
            raise ValueError(f"Invalid mode: {mode}. Must be '3D' or 'FLATTEN'.")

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
        """
        Opens the interactive window, guides the user, and loads the saved selection result.
        NOTE: Due to Open3D version limitations, the user MUST press 'S' to save cropped.ply.
        """
        default_crop_name = "cropped_1.ply"
        print(f"--- MANUAL ROI ({self.mode} MODE) Instructions ---")
        # 🚨 Key tip: Explicitly tell the user they must press the S key
        print(
            ">> Operation: Press [K] to enter selection mode -> Drag mouse to select region -> Press [C] to crop -> Press [S] to save (cropped.ply) -> Press [Q] to exit."
        )
        print(">> You MUST manually press the [S] key to save the cropped result!")

        # Open visualization window (using the most compatible function form)
        o3d.visualization.draw_geometries_with_editing(
            [pcd],
            window_name=f"Manual ROI ({self.mode}) - Select(K) -> Crop(C) -> SAVE(S)",
            width=1024,
            height=768,
        )

        # Load the selected point cloud
        print("\n[Info] Checking for saved selection file...")

        # Check if the file exists, if not, allow the user a chance to re-save or input the correct filename
        if not os.path.exists(default_crop_name):
            print(
                f"[Warning] '{default_crop_name}' not found immediately. This means you likely did not press [S] or saved it under a different name."
            )
            user_in = input(">> Or enter the filename you just saved: ").strip()
            if user_in:
                default_crop_name = user_in

        if not os.path.exists(default_crop_name):
            # If the file still doesn't exist after the attempt, raise an error and abort
            raise FileNotFoundError("[Error] Selection file not found. Aborting.")

        self.cropped_pcd = o3d.io.read_point_cloud(default_crop_name)
        if not self.cropped_pcd.has_points():
            raise ValueError("[Error] Selection is empty.")

        # The cleanup logic remains in the finally block of run_roi_process.

    # --- Internal Method: FLATTEN/3D Mode Processing ---
    def _process_selection_spatial(self) -> o3d.geometry.TriangleMesh:
        """Executes spatial cropping based on distance, used for FLATTEN (2D) and 3D modes."""
        if (
            self.mesh is None
            or self.cropped_pcd is None
            or self.original_points is None
        ):
            raise RuntimeError("Mesh or cropped points are missing.")

        print(f"[Info] Mapping selection ({self.mode}) to original Mesh...")
        cropped_points = np.asarray(self.cropped_pcd.points)

        if self.mode == "FLATTEN":
            # Find neighboring points on the 2D projection plane
            flat_originals = self.original_points.copy()
            flat_originals[:, 2] = 0
            tree = cKDTree(flat_originals)
            # Use query_ball_point to find original points inside the 2D cropped polygon
            indices_list = tree.query_ball_point(cropped_points, r=1e-5)
            valid_indices = set()
            for idx_list in indices_list:
                valid_indices.update(idx_list)
            valid_indices = list(valid_indices)
        else:  # 3D Mode
            # Find original points inside the 3D cropped polygon
            tree = cKDTree(self.original_points)
            # Query nearest vertex to selected points within a small distance
            distances, indices = tree.query(
                cropped_points, k=1, distance_upper_bound=1e-6
            )
            valid_indices = indices[distances != np.inf]

        # Select the mesh by vertex index
        final_mesh = self.mesh.select_by_index(valid_indices)
        final_mesh.remove_degenerate_triangles()
        final_mesh.remove_unreferenced_vertices()

        return final_mesh

    # --- Internal Method: Keep Largest Component ---
    def _keep_largest_component(
        self, mesh: o3d.geometry.TriangleMesh
    ) -> o3d.geometry.TriangleMesh:
        """Analyzes connected components and returns only the largest one."""
        print("[Info] Analyzing connected components to keep the largest mesh...")

        # Find all connected triangle clusters
        with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
            triangle_clusters, cluster_n_triangles, cluster_area = (
                mesh.cluster_connected_triangles()
            )

        if len(cluster_n_triangles) == 0:
            return mesh  # Might be an empty mesh, return as is

        # Find the index of the cluster with the most triangles
        largest_cluster_idx = np.argmax(cluster_n_triangles)

        # Get the array of all triangle IDs
        triangle_clusters = np.asarray(triangle_clusters)

        # Filter out the triangle indices belonging to the largest cluster
        triangles_to_keep_indices = np.where(triangle_clusters == largest_cluster_idx)[
            0
        ]

        # Fix: Manually construct a new mesh using the filtered triangle indices,
        # since select_by_index is for vertices, not triangles.
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)

        # Select the triangles we want to keep using the indices
        selected_triangles = triangles[triangles_to_keep_indices, :]

        # Create the new mesh from the original vertices and the selected triangles
        largest_mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices),
            o3d.utility.Vector3iVector(selected_triangles),
        )

        # --- 修正點：複製顏色 ---
        if mesh.has_vertex_colors():
            largest_mesh.vertex_colors = mesh.vertex_colors
            print("[Info] Vertex colors successfully copied to the new mesh.")
        # ----------------------

        # Clean up unreferenced vertices (這一步會自動移除未被保留三角形引用的頂點)
        largest_mesh.remove_unreferenced_vertices()
        print(
            f"[Info] Kept component with {len(triangles_to_keep_indices)} triangles out of {len(mesh.triangles)} total."
        )

        return largest_mesh

    # --- Public Method: Execute ROI Pipeline ---
    def run_roi_process(self):
        """Executes the complete ROI selection, processing, and saving pipeline."""
        default_crop_name = "cropped_1.ply"
        default_json_name = "cropped_1.json"

        try:
            # 1. Load and repair the mesh
            self._load_and_repair_mesh()

            # 2. Prepare Point Cloud for visualization (pcd)
            pcd = self._prepare_for_visualization()

            # 3. Interactive selection and result loading
            # After execution, cropped.ply should exist
            self._interactive_selection(pcd)

            # 4. Process selection based on mode
            # Since only 3D and FLATTEN modes remain, directly call _process_selection_spatial
            final_mesh = self._process_selection_spatial()

            ### only save the largest connected mesh, so the floating submesh will be removed
            if len(final_mesh.triangles) > 0:
                final_mesh = self._keep_largest_component(final_mesh)

            # 5. Visualize and save the result
            print(f"[Info] Final Mesh has {len(final_mesh.triangles)} triangles.")
            print("[Info] Visualizing Result...")
            o3d.visualization.draw_geometries(
                [final_mesh], window_name="Final Result", mesh_show_back_face=True
            )

            # show the final_mesh area
            print(f"Final ROI Size(cm^2): {final_mesh.get_surface_area()*10000}")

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

        finally:
            # 4. Ensure that the temporary file is deleted regardless of error or user save choice
            if os.path.exists(default_crop_name):
                os.remove(default_crop_name)
                print(f"[Cleanup] Removed temporary file: {default_crop_name}")
            if os.path.exists(default_json_name):
                os.remove(default_json_name)
