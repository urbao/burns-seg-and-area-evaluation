import os
import sys

# Add the parent directory of 'viz' to sys.path to allow running this file directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from tqdm import tqdm
import open3d as o3d
import trimesh
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
FOLDER_PATH = "../data/single_frame/clinical_wounds/P0002_20251022_121015/" 
OUTPUT_VIDEO = "./psr.mp4"
OUTPUT_GIF = "./psr.gif"
# ---------------------

# Resolve FOLDER_PATH relative to the script location if CWD is not viz
if not os.path.exists(FOLDER_PATH):
    _alt_path = os.path.abspath(os.path.join(os.path.dirname(__file__), FOLDER_PATH))
    if os.path.exists(_alt_path):
        FOLDER_PATH = _alt_path

def transfer_colors(mesh_vertices, point_cloud_points, point_cloud_colors):
    """Transfer colors from point cloud to mesh vertices using nearest neighbor."""
    if point_cloud_colors is None:
        return None
    nbrs = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(point_cloud_points)
    _, indices = nbrs.kneighbors(mesh_vertices)
    return point_cloud_colors[indices.flatten()]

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

def generate_psr_visualization():
    print(f">> [PSR Visualization] Loading data from: {FOLDER_PATH}")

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

    # 2. Compute PSR
    print(">> Estimating normals...")
    pcd_o3d = o3d.geometry.PointCloud()
    pcd_o3d.points = o3d.utility.Vector3dVector(pts_3d)
    pcd_o3d.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    pcd_o3d.orient_normals_consistent_tangent_plane(k=30)
    normals = np.asarray(pcd_o3d.normals)

    print(">> Running Poisson Surface Reconstruction...")
    psr_mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd_o3d, depth=9
    )
    
    vertices = np.asarray(psr_mesh.vertices)
    faces = np.asarray(psr_mesh.triangles)
    densities = np.asarray(densities)
    
    # Transfer Colors
    print(">> Transferring colors to mesh...")
    mesh_colors = transfer_colors(vertices, pts_3d, colors)
    
    # Calculate density colors for visualization
    dens_min, dens_max = densities.min(), densities.max()
    dens_norm = (densities - dens_min) / (dens_max - dens_min)
    density_colors = plt.get_cmap('magma')(dens_norm)[:, :3]

    # 3. Setup Visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="PSR Visualization", width=720, height=1280, visible=False)
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_3d)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Normals Visualization (LineSet)
    normal_lines = o3d.geometry.LineSet()
    normal_len = 0.01
    normal_pts = np.vstack([pts_3d, pts_3d + normals * normal_len])
    normal_indices = [[i, i + len(pts_3d)] for i in range(len(pts_3d))]
    normal_lines.points = o3d.utility.Vector3dVector(normal_pts)
    normal_lines.lines = o3d.utility.Vector2iVector([]) # Show later
    normal_lines.colors = o3d.utility.Vector3dVector(np.tile([0, 0, 1], (len(pts_3d), 1)))

    # PSR Mesh
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.vertex_colors = o3d.utility.Vector3dVector(density_colors) # Start with density
    mesh.triangles = o3d.utility.Vector3iVector([]) # Start empty
    
    vis.add_geometry(pcd)
    vis.add_geometry(normal_lines)
    vis.add_geometry(mesh)

    opt = vis.get_render_option()
    opt.point_size = 1.0
    opt.background_color = np.asarray([1, 1, 1]) 
    opt.light_on = True

    # --- Animation ---
    fps = 15
    total_frames = 450
    temp_dir = "temp_frames_psr"
    os.makedirs(temp_dir, exist_ok=True)
    center = pts_3d.mean(axis=0)

    # Sorting faces by density (higher density first)
    face_densities = densities[faces].mean(axis=1)
    sorted_idx = np.argsort(-face_densities) # High density first
    sorted_faces = faces[sorted_idx]

    print(">> Rendering...")
    for i in tqdm(range(total_frames), desc="Rendering"):
        view_ctl = vis.get_view_control()
        angle = np.deg2rad(i * 1.5)
        
        radius = 0.3 
        front = [radius * np.sin(angle), -radius * np.cos(angle), 0.2]
        
        view_ctl.set_front(front)
        view_ctl.set_lookat(center)
        view_ctl.set_up([0, 0, 1])
        view_ctl.set_zoom(1.0)

        if i < 50:
            pass
        elif i < 100:
            t = (i - 50) / 50.0
            normal_lines.lines = o3d.utility.Vector2iVector(normal_indices)
            normal_lines.colors = o3d.utility.Vector3dVector(np.tile([0, 0, 1], (len(pts_3d), 1)) * t)
        
        elif i < 250:
            progress = (i - 100) / 150.0
            num_f = int(progress * len(sorted_faces))
            mesh.triangles = o3d.utility.Vector3iVector(sorted_faces[:num_f])
            mesh.compute_vertex_normals()
            
            # Fade out normals
            t_out = 1.0 - progress
            normal_lines.colors = o3d.utility.Vector3dVector(np.tile([0, 0, 1], (len(pts_3d), 1)) * t_out)
            if progress > 0.9:
                normal_lines.lines = o3d.utility.Vector2iVector([])

        elif i < 280:
            # Filtering: Show final filtered mesh based on density
            threshold_final = np.quantile(densities, 0.05)
            mask = face_densities >= threshold_final
            mesh.triangles = o3d.utility.Vector3iVector(faces[mask])
            mesh.compute_vertex_normals()

        elif i < 350:
            # Transition colors from Density to RGB
            progress = (i - 300) / 50.0
            curr_colors = (1 - progress) * density_colors + progress * mesh_colors
            mesh.vertex_colors = o3d.utility.Vector3dVector(curr_colors)
        
        else:
             # Final view with RGB
             mesh.vertex_colors = o3d.utility.Vector3dVector(mesh_colors)
             threshold = np.quantile(densities, 0.05)
             mask = face_densities >= threshold
             mesh.triangles = o3d.utility.Vector3iVector(faces[mask])
             mesh.compute_vertex_normals()

        vis.update_geometry(pcd)
        vis.update_geometry(normal_lines)
        vis.update_geometry(mesh)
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
    generate_psr_visualization()
