import os
import sys

# Add the parent directory of 'viz' to sys.path to allow running this file directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from tqdm import tqdm
import open3d as o3d
import time

# --- CONFIGURATION ---
FOLDER_PATH = "../data/single_frame/clinical_wounds/P0002_20251022_121015/" 
OUTPUT_VIDEO = "./bpa.mp4"
OUTPUT_GIF = "./bpa.gif"
# ---------------------

# Resolve FOLDER_PATH relative to the script location if CWD is not viz
if not os.path.exists(FOLDER_PATH):
    _alt_path = os.path.abspath(os.path.join(os.path.dirname(__file__), FOLDER_PATH))
    if os.path.exists(_alt_path):
        FOLDER_PATH = _alt_path

def get_mesh_edges(triangles):
    """Extract unique edges (Nx2)"""
    if len(triangles) == 0:
        return np.array([], dtype=np.int32).reshape(0, 2)
    edges = np.vstack([
        triangles[:, [0, 1]],
        triangles[:, [1, 2]],
        triangles[:, [2, 0]]
    ])
    edges = np.sort(edges, axis=1)
    unique_edges = np.unique(edges, axis=0)
    return unique_edges

def generate_test_visualization():
    print(f">> [BPA Radial/Flood Visualization] Loading data from: {FOLDER_PATH}")

    try:
        from common import loader, pre_processing
    except Exception as e:
        print(f"Error during import: {e}")
        return

    # 1. Load Data
    l = loader.Loader()
    rgbs, masks, depths, rgb_paths = l.load_captured_data(FOLDER_PATH, masked_only=True)
    if not rgb_paths: return

    rgb, mask, depth = rgbs[0], masks[0], depths[0]
    depth = pre_processing.bilateral_filter_2d(depth)
    l.depths, l.rgbs, l.masks = [depth], [rgb], [mask]
    pcd_data = l.get_valid_point_clouds()
    pts_3d, colors = pcd_data[0]
    pts_3d, colors = pre_processing.statistical_outliers_filter(pts_3d, colors)
    
    # Downsample
    pts_3d_pcd = o3d.geometry.PointCloud()
    pts_3d_pcd.points = o3d.utility.Vector3dVector(pts_3d)
    pts_3d_pcd.colors = o3d.utility.Vector3dVector(colors)
    down_pcd = pts_3d_pcd.voxel_down_sample(voxel_size=0.002) 
    pts_3d = np.asarray(down_pcd.points)
    colors = np.asarray(down_pcd.colors)
    pts_3d[:, 2] += 1.5 

    # 2. Compute BPA Mesh
    pcd_o3d = o3d.geometry.PointCloud()
    pcd_o3d.points = o3d.utility.Vector3dVector(pts_3d)
    pcd_o3d.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    pcd_o3d.orient_normals_consistent_tangent_plane(k=30)
    
    distances = np.asarray(pcd_o3d.compute_nearest_neighbor_distance())
    avg_dist = np.mean(distances)
    # Radii strategy
    radii_list = [avg_dist, avg_dist * 1.5, avg_dist * 3.0, avg_dist * 4.5]
    
    print(">> Computing BPA...")
    bpa_mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd_o3d, o3d.utility.DoubleVector(radii_list)
    )
    
    faces = np.asarray(bpa_mesh.triangles)
    bpa_vertices = np.asarray(bpa_mesh.vertices)
    print(f">> Generated {len(faces)} faces and {len(bpa_vertices)} vertices")
    
    if len(faces) == 0:
        print("BPA failed. No triangles generated.")
        return

    # --- RADIAL SORTING ---
    center = bpa_vertices.mean(axis=0)
    face_centroids = bpa_vertices[faces].mean(axis=1)
    dist_from_center = np.linalg.norm(face_centroids - center, axis=1)
    sorted_idx = np.argsort(dist_from_center)
    sorted_faces = faces[sorted_idx]

    # 3. Setup Visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="BPA Radial Growth", width=720, height=1280, visible=False)
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_3d)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # The Mesh we animate
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(bpa_vertices)
    # Match colors if possible
    if len(bpa_vertices) == len(pts_3d):
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    else:
        mesh.paint_uniform_color([0.7, 0.7, 0.7])
    mesh.triangles = o3d.utility.Vector3iVector([]) # Start empty

    lines = o3d.geometry.LineSet()
    lines.points = o3d.utility.Vector3dVector(bpa_vertices)
    lines.lines = o3d.utility.Vector2iVector([]) 
    
    vis.add_geometry(pcd)
    vis.add_geometry(mesh)
    vis.add_geometry(lines)

    # Balls
    ball_colors = [[1, 0.7, 0], [0, 0.7, 1], [1, 0, 0.5]]
    ball_radii = [avg_dist * 2, avg_dist * 4, avg_dist * 6]
    balls = []
    for i in range(3):
        ball = o3d.geometry.TriangleMesh.create_sphere(radius=ball_radii[i])
        ball.paint_uniform_color(ball_colors[i])
        vis.add_geometry(ball)
        balls.append(ball)

    opt = vis.get_render_option()
    opt.point_size = 1.0
    opt.background_color = np.asarray([1, 1, 1]) 
    opt.mesh_show_back_face = True
    opt.light_on = True

    # --- Animation ---
    fps = 15
    total_frames = 400
    temp_dir = "temp_frames_test"
    os.makedirs(temp_dir, exist_ok=True)

    print(">> Rendering...")
    for i in tqdm(range(total_frames), desc="Rendering"):
        view_ctl = vis.get_view_control()
        angle = np.deg2rad(i * 1.5)
        
        radius = 0.25 
        front = [radius * np.sin(angle), -radius * np.cos(angle), 0.15]
        # Start far, zoom in
        zoom = 0.15 if i < 30 else 0.15

        view_ctl.set_front(front)
        view_ctl.set_lookat(center)
        view_ctl.set_up([0, 0, 1])
        view_ctl.set_zoom(zoom)

        if i >= 40 and i < 250:
            progress = (i - 40) / 210.0
            num_f = int(progress * len(sorted_faces))
            if num_f > 0:
                current_faces = sorted_faces[:num_f]
                mesh.triangles = o3d.utility.Vector3iVector(current_faces)
                mesh.compute_vertex_normals()
                
                edges = get_mesh_edges(current_faces)
                lines.lines = o3d.utility.Vector2iVector(edges)
                lines.colors = o3d.utility.Vector3dVector(np.tile([1, 0, 0], (len(edges), 1)))

                # Move balls to frontier
                max_d = progress * dist_from_center.max()
                mask = (dist_from_center > max_d - 0.005) & (dist_from_center < max_d + 0.005)
                if np.any(mask):
                    frontier = face_centroids[mask]
                    for j, ball in enumerate(balls):
                        p_idx = int(((j + i/15) / len(balls)) * len(frontier)) % len(frontier)
                        ball.translate(frontier[p_idx], relative=False)
                        vis.update_geometry(ball)

        elif i >= 250:
            mesh.triangles = o3d.utility.Vector3iVector(sorted_faces)
            mesh.compute_vertex_normals()
            lines.lines = o3d.utility.Vector2iVector([])
            for ball in balls:
                ball.translate([10, 10, 10], relative=False)
                vis.update_geometry(ball)

        vis.update_geometry(pcd)
        vis.update_geometry(mesh)
        vis.update_geometry(lines)
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(f"{temp_dir}/f_{i:04d}.jpg", do_render=True)

    vis.destroy_window()

    # Encode
    print(f">> Encoding {OUTPUT_VIDEO}...")
    os.system(f"ffmpeg -y -hide_banner -loglevel error -framerate {fps} -i {temp_dir}/f_%04d.jpg -vf \"pad=ceil(iw/2)*2:ceil(ih/2)*2\" -c:v libx264 -pix_fmt yuv420p {OUTPUT_VIDEO}")

    print(f">> Encoding {OUTPUT_GIF}...")
    palette = "palette.png"
    filters = f"fps={fps},scale=720:-1:flags=lanczos" 
    os.system(f"ffmpeg -v error -i {temp_dir}/f_%04d.jpg -vf \"{filters},palettegen\" -y {palette}")
    os.system(f"ffmpeg -v error -i {temp_dir}/f_%04d.jpg -i {palette} -lavfi \"{filters} [x]; [x][1:v] paletteuse\" -y {OUTPUT_GIF}") 
    
    if os.path.exists(palette): os.remove(palette)
    for f in os.listdir(temp_dir): os.remove(os.path.join(temp_dir, f))
    os.rmdir(temp_dir)
    print(f">> Done! Results: {OUTPUT_VIDEO}, {OUTPUT_GIF}")

if __name__ == "__main__":
    generate_test_visualization()
