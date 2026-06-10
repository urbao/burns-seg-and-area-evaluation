import os
import sys

# Add the parent directory of 'viz' to sys.path to allow running this file directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from tqdm import tqdm
import open3d as o3d

# --- CONFIGURATION ---
FOLDER_PATH = "../data/single_frame/clinical_wounds/P0002_20251022_121015/" 
OUTPUT_VIDEO = "./dt.mp4"
OUTPUT_GIF = "./dt.gif"
# ---------------------

# Resolve FOLDER_PATH relative to the script location if CWD is not viz
if not os.path.exists(FOLDER_PATH):
    _alt_path = os.path.abspath(os.path.join(os.path.dirname(__file__), FOLDER_PATH))
    if os.path.exists(_alt_path):
        FOLDER_PATH = _alt_path

def get_mesh_edges(triangles):
    """從三角形索引中提取不重複的邊 (Nx2)"""
    if len(triangles) == 0:
        return np.array([], dtype=np.int32).reshape(0, 2)
    # 提取三條邊：(0,1), (1,2), (2,0)
    edges = np.vstack([
        triangles[:, [0, 1]],
        triangles[:, [1, 2]],
        triangles[:, [2, 0]]
    ])
    # 排序以去除重複邊（例如 [1,0] 與 [0,1] 視為相同）
    edges = np.sort(edges, axis=1)
    unique_edges = np.unique(edges, axis=0)
    return unique_edges

def generate_visualization_gpu():
    print(f">> [GPU MODE - Enhanced] Loading data from: {FOLDER_PATH}")

    try:
        from common import loader, pre_processing
        from single_frame import delaunay_triangulation as DT
    except Exception as e:
        print(f"Error during import: {e}")
        return

    # 1. Load and Clean Data
    l = loader.Loader()
    rgbs, masks, depths, rgb_paths = l.load_captured_data(FOLDER_PATH, masked_only=True)
    if not rgb_paths: return

    rgb, mask, depth = rgbs[0], masks[0], depths[0]
    depth = pre_processing.bilateral_filter_2d(depth)
    l.depths, l.rgbs, l.masks = [depth], [rgb], [mask]
    pcd_data = l.get_valid_point_clouds()
    pts_3d, colors = pcd_data[0]
    pts_3d, colors = pre_processing.statistical_outliers_filter(pts_3d, colors)
    # Add this after your outlier filter
    pts_3d_pcd = o3d.geometry.PointCloud()
    pts_3d_pcd.points = o3d.utility.Vector3dVector(pts_3d)
    pts_3d_pcd.colors = o3d.utility.Vector3dVector(colors)
    # Voxel downsampling keeps the shape but spaces out the points
    down_pcd = pts_3d_pcd.voxel_down_sample(voxel_size=0.001) 
    pts_3d = np.asarray(down_pcd.points)
    colors = np.asarray(down_pcd.colors)
    # To shift the 3D point cloud UP
    pts_3d[:, 2] += 1.5

    # 2. Setup Algorithm Data
    dt_gen = DT.DelaunayTriangulation(pts_3d, colors)
    dt_gen.compute_triangulation()
    faces = dt_gen.triangulation.simplices

    # 2D Projection
    pts_2d = pts_3d.copy()
    pts_2d[:, 2] = pts_3d[:, 2].min() - 0.01

    face_centroids = pts_3d[faces].mean(axis=1)
    sorted_idx = np.argsort(face_centroids[:, 0])
    sorted_faces = faces[sorted_idx]

    # 3. Setup Open3D Visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Delaunay Visualization", width=720, height=1280, visible=False)
    
    # Initialize Geometries
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_3d)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(pts_3d)
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    mesh.triangles = o3d.utility.Vector3iVector([])

    lines = o3d.geometry.LineSet()
    lines.points = o3d.utility.Vector3dVector(pts_3d)
    lines.lines = o3d.utility.Vector2iVector([]) 
    lines.colors = o3d.utility.Vector3dVector([])

    vis.add_geometry(pcd)
    vis.add_geometry(mesh)
    vis.add_geometry(lines)

    opt = vis.get_render_option()
    opt.point_size = 1.0
    opt.background_color = np.asarray([1, 1, 1]) 
    opt.line_width = 1.0

    # --- Animation Parameters ---
    fps = 15
    total_frames = 400 # INCREASED: Total frames from 300 to 400 to make room for slower triangulation
    temp_dir = "temp_frames_gpu"
    os.makedirs(temp_dir, exist_ok=True)
    center = pts_3d.mean(axis=0)

    print(">> Starting Enhanced Rendering...")
    for i in tqdm(range(total_frames), desc="Rendering"):
        view_ctl = vis.get_view_control()
        angle = np.deg2rad(i * 1.2)
        
        radius = 0.5 
        front = [radius * np.sin(angle), -radius * np.cos(angle), 0.2]
        
        # --- DYNAMIC ZOOM LOGIC ---
        base_zoom = 1.0
        zoomed_in = 1.0 # Lower value means closer zoom
        
        if i < 60:
            current_zoom = base_zoom
        elif i < 100: # Smoothly zoom IN while flattening
            t_zoom = (i - 60) / 40
            current_zoom = base_zoom * (1 - t_zoom) + zoomed_in * t_zoom
        elif i < 300: # Hold the zoom IN during triangulation
            current_zoom = zoomed_in
        elif i < 340: # Smoothly zoom OUT while rising back up
            t_zoom = (i - 300) / 40
            current_zoom = zoomed_in * (1 - t_zoom) + base_zoom * t_zoom
        else:
            current_zoom = base_zoom
        # --------------------------

        view_ctl.set_front(front)
        view_ctl.set_lookat(center)
        view_ctl.set_up([0, 0, 1])
        view_ctl.set_zoom(current_zoom) # Apply dynamic zoom

        # 4. Segments Logic
        if i < 60: 
            pass 

        elif i < 100: # 壓平
            t = (i - 60) / 40
            curr_pts = (1-t)*pts_3d + t*pts_2d
            pcd.points = o3d.utility.Vector3dVector(curr_pts)
            lines.points = o3d.utility.Vector3dVector(curr_pts)

        elif i < 300: # MODIFIED: 2D 增長與紅色邊框 (Takes 200 frames instead of 100)
            progress = (i - 100) / 200.0 # Denominator changed to match new duration
            num_f = int(progress * len(sorted_faces))
            current_faces = sorted_faces[:num_f]
            
            mesh.vertices = o3d.utility.Vector3dVector(pts_2d)
            mesh.triangles = o3d.utility.Vector3iVector(current_faces)
            
            current_edges = get_mesh_edges(current_faces)
            lines.points = o3d.utility.Vector3dVector(pts_2d)
            lines.lines = o3d.utility.Vector2iVector(current_edges) 
            
            if len(current_edges) > 0: # Safety check to prevent errors
                colors_lines = np.tile([1.0, 0.0, 0.0], (len(current_edges), 1))
                lines.colors = o3d.utility.Vector3dVector(colors_lines)

        elif i < 340: # MODIFIED: 升起 (Shifted timeline due to longer triangulation)
            t = (i - 300) / 40
            curr_pts = (1-t)*pts_2d + t*pts_3d
            mesh.vertices = o3d.utility.Vector3dVector(curr_pts)
            lines.points = o3d.utility.Vector3dVector(curr_pts)
            if len(lines.lines) > 0:
                colors_lines = np.tile([1.0, 0.0, 0.0], (len(lines.lines), 1)) * (1-t)
                lines.colors = o3d.utility.Vector3dVector(colors_lines)

        else: # 最終展示
            mesh.vertices = o3d.utility.Vector3dVector(pts_3d)
            lines.lines = o3d.utility.Vector2iVector([]) 

        # 刷新渲染器
        vis.update_geometry(pcd)
        vis.update_geometry(mesh)
        vis.update_geometry(lines)
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(f"{temp_dir}/f_{i:04d}.jpg", do_render=True)

    vis.destroy_window()

    # 5. Encoding (MP4)
    print(f">> Encoding {OUTPUT_VIDEO}...")
    cmd_mp4 = f"ffmpeg -y -hide_banner -loglevel error -framerate {fps} -i {temp_dir}/f_%04d.jpg -vf \"pad=ceil(iw/2)*2:ceil(ih/2)*2\" -c:v libx264 -pix_fmt yuv420p {OUTPUT_VIDEO}"
    os.system(cmd_mp4)

    # 6. Encoding (High-Quality GIF)
    print(f">> Encoding {OUTPUT_GIF} (High Quality)...")
    palette = "palette.png"
    filters = f"fps={fps},scale=720:-1:flags=lanczos" 
    

    cmd_palette = f"ffmpeg -v error -framerate {fps} -i {temp_dir}/f_%04d.jpg -vf \"{filters},palettegen\" -y {palette}"
    cmd_gif = f"ffmpeg -v error -framerate {fps} -i {temp_dir}/f_%04d.jpg -i {palette} -lavfi \"{filters} [x]; [x][1:v] paletteuse\" -y {OUTPUT_GIF}" 

    os.system(cmd_palette)
    os.system(cmd_gif)
    
    if os.path.exists(palette):
        os.remove(palette)
    
    for f in os.listdir(temp_dir): os.remove(os.path.join(temp_dir, f))
    os.rmdir(temp_dir)
    print(">> Done!")

if __name__ == "__main__":
    generate_visualization_gpu()
