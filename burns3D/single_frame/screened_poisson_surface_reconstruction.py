import time
import trimesh
import pymeshlab as ml
import numpy as np
import open3d as o3d
from sklearn.neighbors import NearestNeighbors

def transfer_colors(mesh_vertices, point_cloud_points, point_cloud_colors):
    """使用最近鄰搜尋將點雲顏色轉移至網格頂點。"""
    if point_cloud_colors is None:
        return None
    # 建立 KD-Tree 進行高效搜尋
    nbrs = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(point_cloud_points)
    _, indices = nbrs.kneighbors(mesh_vertices)
    return point_cloud_colors[indices.flatten()]

class ScreenedPoissonReconstruction:
    """
    使用 PyMeshLab 實作 Screened Poisson Surface Reconstruction 並加入後處理裁剪。
    SPSR 會嘗試生成封閉曲面，因此需要透過距離裁剪來移除缺失數據區域的膨脹偽影。
    """
    def __init__(self, points, colors=None):
        """
        初始化點雲數據。
        Args:
            points (ndarray): Nx3 NumPy 陣列。
            colors (ndarray): Nx3 NumPy 陣列，範圍 [0, 255] 或 [0.0, 1.0]。
        """
        self.points = points
        self.colors = colors

    def generate_mesh(self, depth=9, interpolation_weight=4, trim_dist=0.01):
        """
        執行 SPSR 並進行距離裁剪。
        Args:
            depth (int): 八叉樹深度，影響網格精細度 [cite: 212, 293]。
            interpolation_weight (float): 篩選權重，越高越貼合原始點位 [cite: 81]。
            trim_dist (float): 裁剪距離閾值。頂點若距離點雲超過此數值則被刪除。
        """
        start_time = time.time()

        # 1. 法向量估算 (SPSR 核心需求)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.points)
        # 使用混合搜尋估計法向量
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        # 確保法向量方向一致，避免產生片狀偽影
        pcd.orient_normals_consistent_tangent_plane(k=30)
        normals = np.asarray(pcd.normals)

        # 2. PyMeshLab 重建
        ms = ml.MeshSet()
        new_mesh = ml.Mesh(vertex_matrix=self.points, v_normals_matrix=normals)
        ms.add_mesh(new_mesh, "pc_with_normals")

        # 呼叫 Screened Poisson 濾波器
        # 注意：參數名稱可能隨 PyMeshLab 版本變動 (如 pointweight 或 interpweight)
        ms.apply_filter(
            'generate_surface_reconstruction_screened_poisson',
            depth=depth,
            pointweight=interpolation_weight,
            preclean=True
        )

        final_mesh = ms.current_mesh()
        vertices = final_mesh.vertex_matrix()
        faces = final_mesh.face_matrix()

        # 3. 後處理裁剪 (Post-processing Trimming)
        # 為了解決 SPSR 將物體連接到 Bounding Box 邊界的問題 [cite: 34, 35]
        # 我們計算重建網格的頂點到原始點雲的最短距離
        nbrs_trim = NearestNeighbors(n_neighbors=1).fit(self.points)
        distances, _ = nbrs_trim.kneighbors(vertices)
        
        # 建立有效頂點遮罩：距離小於閾值的才保留
        valid_mask = distances.flatten() < trim_dist
        
        # 使用 trimesh 進行拓樸更新
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        mesh.update_vertices(valid_mask)
        # 移除因頂點刪除而懸空的孤立點與退化面
        mesh.remove_unreferenced_vertices()
        mesh.remove_degenerate_faces()

        # 4. 顏色轉移與封裝
        if self.colors is not None:
            # 傳遞過濾後的頂點進行顏色映射
            vertex_colors = transfer_colors(mesh.vertices, self.points, self.colors)
            mesh.visual.vertex_colors = vertex_colors

        end_time = time.time()
        exec_time = end_time - start_time
        
        print(f"   SPSR 完成: 頂點數={len(mesh.vertices)}, 耗時={exec_time:.2f}s")
        return mesh, exec_time
