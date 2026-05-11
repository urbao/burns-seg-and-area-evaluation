import numpy as np
import trimesh
import cv2
import time 
from shapely.geometry import Polygon

def calculate_area_by_2D_projection(rgb_img, depth_img, fx, fy, cx, cy, mask, masked_only=False):
    """
    Calculate 2D area using Martin Newell's method for best-fit plane projection.
    """
    start_time = time.time()
    if not masked_only or mask is None:
        print("Warning: Mask is required to find the wound contours.")
        return 0.0

    # 1. Binarize the mask and find the external contour
    mask_uint8 = (mask * 255).astype(np.uint8)
    _, thresh = cv2.threshold(mask_uint8, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        print("Warning: No contours found in the mask.")
        return 0.0

    largest_contour = max(contours, key=cv2.contourArea).squeeze()
    
    if largest_contour.ndim == 1:
        largest_contour = np.expand_dims(largest_contour, axis=0)

    # 2. Convert 2D contour points to 3D space
    points_3d = []
    for point in largest_contour:
        u, v = point[0], point[1]
        z = float(depth_img[v, u])

        if z <= 0.0:
            continue
            
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        points_3d.append([x, y, z])

    points_3d = np.array(points_3d)
    n_points = len(points_3d)

    if n_points < 3:
        print("Warning: Not enough valid 3D points on the contour.")
        return 0.0

    # 3. Apply Martin Newell's method for the 3D projection
    nx, ny, nz = 0.0, 0.0, 0.0
    for i in range(n_points):
        curr_pt = points_3d[i]
        next_pt = points_3d[(i + 1) % n_points]
        
        nx += (curr_pt[1] - next_pt[1]) * (curr_pt[2] + next_pt[2])
        ny += (curr_pt[2] - next_pt[2]) * (curr_pt[0] + next_pt[0])
        nz += (curr_pt[0] - next_pt[0]) * (curr_pt[1] + next_pt[1])

    # 4. Calculate final area (multiplying by 10000 to convert m^2 to cm^2)
    normal_length = np.sqrt(nx**2 + ny**2 + nz**2)
    projected_area_cm2 = (0.5 * normal_length) * 10000.0

    end_time = time.time()
    exec_time = end_time - start_time

    # Get unit normal vector of the best-fit plane
    normal = np.array([nx, ny, nz]) / normal_length
    
    # Find the centroid of the contour to act as the plane origin
    centroid = np.mean(points_3d, axis=0)
    
    # Project all 3D contour points exactly onto the best-fit plane
    # Formula: p_proj = p - dot(p - centroid, normal) * normal
    vectors_to_centroid = points_3d - centroid
    distances = np.dot(vectors_to_centroid, normal)
    projected_points_3d = points_3d - np.outer(distances, normal)
    
    # To triangulate the 3D polygon, we temporarily transform it to a 2D plane
    transform_matrix = trimesh.geometry.plane_transform(origin=centroid, normal=normal)
    points_2d = trimesh.transform_points(projected_points_3d, transform_matrix)[:, :2]
    
    # Use Shapely to create a 2D polygon and Trimesh to triangulate it safely (handles concave shapes)
    shapely_poly = Polygon(points_2d)
    vertices_2d, faces = trimesh.creation.triangulate_polygon(shapely_poly)
    
    # Using Heron's formula to calculate the surface area
    # area = 0 
    # for face in faces: 
    #     p1, p2, p3 = vertices_2d[face]
    #     a = np.linalg.norm(p1 - p2)
    #     b = np.linalg.norm(p2 - p3)
    #     c = np.linalg.norm(p3 - p1)
    #     s = (a + b + c) / 2
    #     area += np.sqrt(max(s * (s-a) * (s-b) * (s-c), 0))
    # print(f"Heron's: {area*10000.0} cm^2")

    # Transform the triangulated 2D vertices back to the original 3D space
    vertices_3d_temp = np.column_stack((vertices_2d, np.zeros(len(vertices_2d))))
    transform_matrix_inv = np.linalg.inv(transform_matrix)
    final_vertices_3d = trimesh.transform_points(vertices_3d_temp, transform_matrix_inv)
    
    # Create the final Trimesh object and export it
    projected_mesh = trimesh.Trimesh(vertices=final_vertices_3d, faces=faces, process=False)
    
    # Create the final Trimesh object
    projected_mesh = trimesh.Trimesh(vertices=final_vertices_3d, faces=faces, process=False)
    
    # ---------------------------------------------------------
    # assign the mesh with the actual color from the rgb_img
    # ---------------------------------------------------------
    if rgb_img is not None:
        vertex_colors = []
        img_h, img_w = rgb_img.shape[:2]
        for vertex in final_vertices_3d: 
            x, y, z = vertex
            # 避免 z 為 0 導致除以零的錯誤
            if z > 0:
                # 將 3D 頂點反推回 2D 影像的 (u, v) 像素座標
                u = int(round((x * fx / z) + cx))
                v = int(round((y * fy / z) + cy))
                
                # 確保算出來的像素座標不會超出影像邊界
                u = np.clip(u, 0, img_w - 1)
                v = np.clip(v, 0, img_h - 1)
                
                # 從 RGB 影像中取出該點的顏色
                color = rgb_img[v, u]
                
                # Trimesh 預期顏色的格式是 RGBA (0-255)
                vertex_colors.append([color[0], color[1], color[2], 255])
            else:
                # 如果深度異常，給予預設灰色
                vertex_colors.append([128, 128, 128, 255])
                
        # 將算好的顏色陣列賦值給 Mesh 的頂點
        projected_mesh.visual.vertex_colors = np.array(vertex_colors, dtype=np.uint8)
    else:
        # 如果沒有載入 RGB 影像，使用預設的半透明藍色
        projected_mesh.visual.vertex_colors = [0, 0, 0, 200]

    return projected_mesh, projected_area_cm2, exec_time
