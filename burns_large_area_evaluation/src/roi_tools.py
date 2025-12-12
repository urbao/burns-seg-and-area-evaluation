import open3d as o3d
import numpy as np
import os
from scipy.spatial import cKDTree
from typing import Optional


class ROITools:
    """
    Tool class for Region of Interest (ROI) selection on a 3D mesh.

    Supports modes:
      - 'FLATTEN' (2D cookie-cutter cropping)
      - '3D' (Standard spatial cropping)
    """

    def __init__(self, mesh_filepath: str, mode: str = "3D"):  # 1. 預設模式改為 "3D"
        """
        Initializes the ROITools instance.

        Args:
            mesh_filepath (str): Path to the 3D mesh file.
            mode (str): Selection mode ('FLATTEN' or '3D').
        """
        if mode not in ["3D", "FLATTEN"]:  # 2. 移除 SEED 模式檢查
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
        default_crop_name = "cropped.ply"

        print(f"--- MANUAL ROI ({self.mode} MODE) Instructions ---")
        # 🚨 關鍵提示：明確告知使用者必須按下 S 鍵
        print(
            ">> 操作: [K] 鍵進入選取模式 -> 拖曳滑鼠選擇區域 -> [C] 鍵裁切 -> [S] 鍵儲存 (cropped.ply) -> [Q] 鍵退出."
        )
        print(">> 必須手動按下 [S] 鍵儲存裁切結果！")

        # 開啟視覺化視窗 (使用兼容性最好的函式形式)
        o3d.visualization.draw_geometries_with_editing(
            [pcd],
            window_name=f"Manual ROI ({self.mode}) - Select(K) -> Crop(C) -> SAVE(S)",
            width=1024,
            height=768,
        )

        # Load the selected point cloud
        print("\n[Info] Checking for saved selection file...")

        # 檢查檔案是否存在，如果不存在，讓使用者有機會重新儲存
        if not os.path.exists(default_crop_name):
            print(
                f"[Warning] '{default_crop_name}' 未立即找到。這表示您可能沒有按下 [S] 鍵或是儲存為其他檔名。"
            )
            user_in = input(">> 或輸入剛才儲存檔名: ").strip()
            if user_in:
                default_crop_name = user_in

        if not os.path.exists(default_crop_name):
            # 如果嘗試後檔案仍然不存在，則報錯中止
            raise FileNotFoundError("[Error] Selection file not found. Aborting.")

        self.cropped_pcd = o3d.io.read_point_cloud(default_crop_name)
        if not self.cropped_pcd.has_points():
            raise ValueError("[Error] Selection is empty.")

        # 清理邏輯仍然保留在 run_roi_process 的 finally 區塊。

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

    # --- Public Method: Execute ROI Pipeline ---
    def run_roi_process(self):
        """Executes the complete ROI selection, processing, and saving pipeline."""
        default_crop_name = "cropped_1.ply"

        try:
            # 1. Load and repair the mesh
            self._load_and_repair_mesh()

            # 2. Prepare Point Cloud for visualization (pcd)
            pcd = self._prepare_for_visualization()

            # 3. Interactive selection and result loading
            # 執行後，cropped.ply 應該存在
            self._interactive_selection(pcd)

            # 4. Process selection based on mode
            # 由於只剩下 3D 和 FLATTEN 模式，直接調用 _process_selection_spatial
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

        finally:
            # 4. 確保無論發生什麼錯誤或使用者是否儲存，都刪除 temporary file
            if os.path.exists(default_crop_name):
                os.remove(default_crop_name)
                print(f"[Cleanup] Removed temporary file: {default_crop_name}")
