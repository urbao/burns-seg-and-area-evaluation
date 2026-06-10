import os
import sys

# Add the parent directory of 'viz' to sys.path to allow running this file directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import cv2
import trimesh
from tqdm import tqdm
import open3d as o3d
from shapely.geometry import Polygon

# --- CONFIGURATION ---
FOLDER_PATH = "../data/single_frame/clinical_wounds/P0002_20251022_121015/" 
OUTPUT_VIDEO = "./bfpp.mp4"
OUTPUT_GIF = "./bfpp.gif"
# ---------------------

# Resolve FOLDER_PATH relative to the script location if CWD is not viz
if not os.path.exists(FOLDER_PATH):
    _alt_path = os.path.abspath(os.path.join(os.path.dirname(__file__), FOLDER_PATH))
    if os.path.exists(_alt_path):
        FOLDER_PATH = _alt_path

def generate_bfpp_visualization():
    print(f">> [BFPP Visualization - Filtered Only] Loading data from: {FOLDER_PATH}")

    try:
        from common import loader, pre_processing
    except Exception:
        try:
            from ..common import loader, pre_processing
        except Exception as e:
            print(f"Error during import: {e}")
            return

    # 1. Load Data (Masked Only)
    l = loader.Loader()
    rgbs, masks, depths, rgb_paths = l.load_captured_data(FOLDER_PATH, masked_only=True)
    if not rgb_paths: return

    # RGB swap from BGR to RGB
    rgb = rgbs[0][:, :, ::-1] 
    mask = masks[0]
    depth = depths[0]
    img_h, img_w = rgb.shape[:2]
    fx = l.get_fx()
    fy = l.get_fy()
    cx = l.get_cx()
    cy = l.get_cy()
    
    depth = pre_processing.bilateral_filter_2d(depth)
    l.depths, l.rgbs, l.masks = [depth], [rgb], [mask]
    
    # 2. Extract Wound Point Cloud
    pcd_data = l.get_valid_point_clouds()
    pts_wound, colors_wound = pcd_data[0]
    pts_wound, colors_wound = pre_processing.statistical_outliers_filter(pts_wound, colors_wound)
    pts_wound[:, 2] += 1.5 # Shift UP
    
    # Downsample
    pcd_w = o3d.geometry.PointCloud()
    pcd_w.points = o3d.utility.Vector3dVector(pts_wound)
    pcd_w.colors = o3d.utility.Vector3dVector(colors_wound)
    pcd_w = pcd_w.voxel_down_sample(0.002)
    pts_wound, colors_wound = np.asarray(pcd_w.points), np.asarray(pcd_w.colors)

    # 3. BFPP Logic - Contour & Plane
    mask_uint8 = (mask * 255).astype(np.uint8)
    _, thresh = cv2.threshold(mask_uint8, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    largest_contour = max(contours, key=cv2.contourArea).squeeze()
    
    points_3d_contour = []
    for point in largest_contour:
        u_c, v_c = point[0], point[1]
        z_c = float(depth[v_c, u_c])
        if z_c <= 0.0: continue
        points_3d_contour.append([(u_c - cx) * z_c / fx, (v_c - cy) * z_c / fy, z_c + 1.5])
    points_3d_contour = np.array(points_3d_contour)
    n_points = len(points_3d_contour)
    
    # Plane Normal
    nx, ny, nz = 0.0, 0.0, 0.0
    for i in range(n_points):
        p1, p2 = points_3d_contour[i], points_3d_contour[(i + 1) % n_points]
        nx += (p1[1] - p2[1]) * (p1[2] + p2[2])
        ny += (p1[2] - p2[2]) * (p1[0] + p2[0])
        nz += (p1[0] - p2[0]) * (p1[1] + p2[1])
    normal = np.array([nx, ny, nz]) / np.sqrt(nx**2 + ny**2 + nz**2)
    centroid = np.mean(points_3d_contour, axis=0)
    
    # Flattening data
    projected_pts_wound = pts_wound - np.outer(np.dot(pts_wound - centroid, normal), normal)
    projected_contour = points_3d_contour - np.outer(np.dot(points_3d_contour - centroid, normal), normal)
    
    # Triangulate
    transform_matrix = trimesh.geometry.plane_transform(origin=centroid, normal=normal)
    points_2d = trimesh.transform_points(projected_contour, transform_matrix)[:, :2]
    vertices_2d, faces = trimesh.creation.triangulate_polygon(Polygon(points_2d))
    final_vertices_3d = trimesh.transform_points(np.column_stack((vertices_2d, np.zeros(len(vertices_2d)))), np.linalg.inv(transform_matrix))

    # Color mesh
    mesh_colors = []
    for v_3d in final_vertices_3d:
        z_v = v_3d[2] - 1.5
        u_v = np.clip(int(round((v_3d[0] * fx / z_v) + cx)), 0, img_w - 1)
        v_v = np.clip(int(round((v_3d[1] * fy / z_v) + cy)), 0, img_h - 1)
        mesh_colors.append(rgb[v_v, u_v] / 255.0)
    mesh_colors = np.array(mesh_colors)

    # 4. Setup Visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="BFPP Filtered Visualization", width=720, height=1280, visible=False)
    
    pcd_wound = o3d.geometry.PointCloud()
    pcd_wound.points = o3d.utility.Vector3dVector(pts_wound)
    pcd_wound.colors = o3d.utility.Vector3dVector(colors_wound)
    
    contour_lines = o3d.geometry.LineSet()
    contour_lines.points = o3d.utility.Vector3dVector(points_3d_contour)
    contour_lines.lines = o3d.utility.Vector2iVector([[i, (i + 1) % n_points] for i in range(n_points)])
    contour_lines.colors = o3d.utility.Vector3dVector(np.tile([0, 1, 0], (n_points, 1)))
    
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(final_vertices_3d)
    mesh.vertex_colors = o3d.utility.Vector3dVector(mesh_colors)
    mesh.triangles = o3d.utility.Vector3iVector([]) # Empty
    
    vis.add_geometry(pcd_wound)
    vis.add_geometry(contour_lines)
    vis.add_geometry(mesh)

    opt = vis.get_render_option()
    opt.background_color = np.asarray([1, 1, 1]) 
    opt.point_size = 1.0
    opt.mesh_show_back_face = True
    opt.light_on = True

    # 5. Animation
    fps, total_frames = 15, 350
    temp_dir = "temp_frames_bfpp"
    os.makedirs(temp_dir, exist_ok=True)

    print(">> Rendering...")
    for i in tqdm(range(total_frames), desc="Rendering"):
        view_ctl = vis.get_view_control()
        angle = np.deg2rad(i * 1.5)
        view_ctl.set_front([0.3 * np.sin(angle), -0.3 * np.cos(angle), 0.2])
        view_ctl.set_lookat(centroid)
        view_ctl.set_up([0, 0, 1])
        view_ctl.set_zoom(1.0)

        # 0-60: Show Filtered Wound Point Cloud
        if i < 60:
            contour_lines.colors = o3d.utility.Vector3dVector(np.tile([0, 1, 0], (n_points, 1)) * 0)

        # 60-120: Show Contour Line
        elif i < 120:
            t = (i - 60) / 60.0
            contour_lines.colors = o3d.utility.Vector3dVector(np.tile([0, 1, 0], (n_points, 1)) * t)

        # 120-200: Flatten Wound Points and Contour
        elif i < 200:
            t = (i - 120) / 80.0
            pcd_wound.points = o3d.utility.Vector3dVector((1 - t) * pts_wound + t * projected_pts_wound)
            contour_lines.points = o3d.utility.Vector3dVector((1 - t) * points_3d_contour + t * projected_contour)

        # 200-300: Mesh Grow
        elif i < 300:
            progress = (i - 200) / 100.0
            face_dist = np.linalg.norm(final_vertices_3d[faces].mean(axis=1) - centroid, axis=1)
            num_f = int(progress * len(faces))
            if num_f > 0:
                mesh.triangles = o3d.utility.Vector3iVector(faces[np.argsort(face_dist)[:num_f]])
                mesh.compute_vertex_normals()
            # Fade out points
            pcd_wound.colors = o3d.utility.Vector3dVector(colors_wound * (1 - progress))
            contour_lines.colors = o3d.utility.Vector3dVector(np.tile([0, 1, 0], (n_points, 1)) * (1 - progress))

        else: # Final Rotate
            mesh.triangles = o3d.utility.Vector3iVector(faces)
            mesh.compute_vertex_normals()
            pcd_wound.points = o3d.utility.Vector3dVector([[0,0,-10]])

        vis.update_geometry(pcd_wound)
        vis.update_geometry(contour_lines)
        vis.update_geometry(mesh)
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(f"{temp_dir}/f_{i:04d}.jpg", do_render=True)

    vis.destroy_window()
    os.system(f"ffmpeg -y -hide_banner -loglevel error -framerate {fps} -i {temp_dir}/f_%04d.jpg -vf \"pad=ceil(iw/2)*2:ceil(ih/2)*2\" -c:v libx264 -pix_fmt yuv420p {OUTPUT_VIDEO}")
    os.system(f"ffmpeg -v error -i {temp_dir}/f_%04d.jpg -vf \"fps={fps},scale=720:-1:flags=lanczos,palettegen\" -y palette.png")
    os.system(f"ffmpeg -v error -i {temp_dir}/f_%04d.jpg -i palette.png -lavfi \"fps={fps},scale=720:-1:flags=lanczos [x]; [x][1:v] paletteuse\" -y {OUTPUT_GIF}")
    if os.path.exists("palette.png"): os.remove("palette.png")
    for f in os.listdir(temp_dir): os.remove(os.path.join(temp_dir, f))
    os.rmdir(temp_dir)
    print(">> Done!")

if __name__ == "__main__":
    generate_bfpp_visualization()
