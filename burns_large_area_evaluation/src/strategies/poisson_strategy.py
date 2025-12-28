from tqdm import tqdm
import numpy as np
import open3d as o3d
import copy

from src.strategies.reconstruction_strategy import ReconstructionStrategy


class PoissonStrategy(ReconstructionStrategy):
    def run(self, pipeline):
        print("Starting Poisson Surface Reconstruction...")

        combined_pcd = o3d.geometry.PointCloud()

        print("> Merging aligned point clouds...")
        # iterate all the accepted_indices to retrieve the final combined point cloud
        for node_idx, pcd_idx in enumerate(
            tqdm(pipeline.accepted_indices, desc="Merging PCDs")
        ):
            pcd = pipeline.pcds[pcd_idx]
            pcd_transformed = copy.deepcopy(pcd)
            pcd_transformed.transform(pipeline.pose_graph.nodes[node_idx].pose)
            combined_pcd += pcd_transformed

        # esimate the normals in the point cloud based on the neighbors, used for solving the Poisson equation
        print("> Estimating normals for global point cloud...")
        combined_pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=pipeline.cfg.General.VOXEL_SIZE * 5, max_nn=30
            )
        )
        # make the normals pointing in the same orientation because the normal estimation might have some outward and some inward vectors
        combined_pcd.orient_normals_consistent_tangent_plane(100)

        print(
            f"> Running Screened Poisson Reconstruction (Depth={pipeline.cfg.Reconstruction.Poisson.DEPTH})..."
        )
        # poisson reconstruction uses an octree to subdivide he 3D space occupied by the point cloud
        # the depth means the maximum iterative depth, higher value takes more time to compute but generate finer, high-resolution mesh
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            combined_pcd, depth=pipeline.cfg.Reconstruction.Poisson.DEPTH
        )

        if len(densities) == 0:
            print("[Warning] Poisson failed to generate densities.")
            pipeline.final_mesh = mesh
            return

        # remove the low density vertices due to potential outliers
        vertices_to_remove = densities < np.quantile(
            densities, pipeline.cfg.Reconstruction.Poisson.MIN_DENSITY
        )
        mesh.remove_vertices_by_mask(vertices_to_remove)

        mesh.remove_unreferenced_vertices()
        mesh.remove_degenerate_triangles()
        print("> Filtering small floating components (Keep Largest)...")

        with o3d.utility.VerbosityContextManager(
            o3d.utility.VerbosityLevel.Debug
        ) as cm:
            triangle_clusters, cluster_n_triangles, _ = (
                mesh.cluster_connected_triangles()
            )

        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)

        if len(cluster_n_triangles) > 0:
            largest_cluster_idx = cluster_n_triangles.argmax()
            triangles_to_remove = triangle_clusters != largest_cluster_idx
            mesh.remove_triangles_by_mask(triangles_to_remove)
            mesh.remove_unreferenced_vertices()
            print(f"> Removed {len(cluster_n_triangles) - 1} small floating artifacts.")
        pipeline.final_mesh = mesh
        print("Poisson Reconstruction Done.")
