from abc import ABC, abstractmethod
import os
import glob
from tqdm import tqdm
import numpy as np
import trimesh
import open3d as o3d

from src import data_loader, utils, preprocessing


### define the default pipeline class, including common functions. E.g., load_data, export_results, and run_all
class BasePipeline(ABC):
    def __init__(self, config):
        self.cfg = config
        self.loaders = []
        self.pcds = []
        self.pose_graph = None
        self.final_mesh = None
        self.accepted_indices = None  # this will record which frames is kept because some frames might get dropped due to the low fitness
        self.use_gpu = self.cfg.check_gpu()

    def load_data(self):
        # try to capture all the directory under the ROOT_FOLDER
        valid_dirs = sorted(
            [
                d
                for d in glob.glob(os.path.join(self.cfg.ROOT_FOLDER, "*"))
                if os.path.isdir(d)
            ]
        )
        # show the log
        print(f"Found {len(valid_dirs)} frames. Loading...")
        print(f"[Info] Bilateral filter: {self.cfg.Preprocessing.BILATERAL_FILTER}")
        print(
            f"[Info] Centroid distance outliers filter: {self.cfg.Preprocessing.CENTROID_DIST_OUTLIERS_FILTER}"
        )
        print(
            f"[Info] Statistical outliers filter: {self.cfg.Preprocessing.STATISTICAL_OUTLIERS_FILTER}"
        )
        print(
            f"[Info] Radius outliers filter: {self.cfg.Preprocessing.RADIUS_OUTLIERS_FILTER}"
        )
        print(
            f"[Info] DBScan outliers filter: {self.cfg.Preprocessing.DBSCAN_OUTLIERS_FILTER}"
        )
        print(f"[Info] 3D Reconstruction: {self.cfg.Reconstruction.METHOD}")

        # laod all the data int the valid_dirs
        for dirpath in tqdm(valid_dirs):
            try:
                loader = data_loader.Data_Loader(
                    os.path.join(dirpath, "Depth_Mask.png"),
                    os.path.join(dirpath, "depth.raw"),
                    os.path.join(dirpath, "metaData.json"),
                    os.path.join(dirpath, "color.jpg"),
                    masked_only=self.cfg.General.MASKED_ONLY,
                    bilateral_filter_depth_data=self.cfg.Preprocessing.BILATERAL_FILTER,
                )
                self.loaders.append(loader)

                # get the valid point clouds and convert it to the Open3D format for further operation
                points, colors = loader.get_valid_point_clouds()
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(points)
                pcd.colors = o3d.utility.Vector3dVector(colors)

                # apply the preprocessing-filter based on the configuration
                if self.cfg.Preprocessing.CENTROID_DIST_OUTLIERS_FILTER:
                    pcd = preprocessing.centroid_distance_outliers_filter(
                        pcd, percentile=95
                    )

                if self.cfg.Preprocessing.STATISTICAL_OUTLIERS_FILTER:
                    pcd = preprocessing.statistical_outliers_filter(
                        pcd, k=50, std_ratio=1.0
                    )

                if self.cfg.Preprocessing.RADIUS_OUTLIERS_FILTER:
                    pcd = preprocessing.radius_outliers_filter(
                        pcd, nb_points=16, radius=0.05
                    )

                if self.cfg.Preprocessing.DBSCAN_OUTLIERS_FILTER:
                    pcd = preprocessing.DBSCAN_outliers_filter(
                        pcd, eps=0.02, min_points=10
                    )

                # apply the voxel downsampling to reduce the computation complexity
                pcd = preprocessing.voxel_downsampling(pcd, self.cfg.General.VOXEL_SIZE)
                self.pcds.append(pcd)

            except Exception as e:
                print(f"Error loading {dirpath}: {e}")

        if len(self.pcds) < 2:
            raise ValueError("Not enough frames to reconstruct.")

    ### run_registration and run_fusion will be defined in the non_sequential_pipeline.py and sequential_pipeline.py later
    @abstractmethod
    def run_registration(self):
        pass

    @abstractmethod
    def run_fusion(self):
        pass

    def export_results(self):
        if self.final_mesh is None:
            print("No mesh to export.")
            return

        # extract the vertices, triangles, and vertex_colors from the final_mesh
        vertices = np.asarray(self.final_mesh.vertices)
        triangles = np.asarray(self.final_mesh.triangles)
        vertex_colors = np.asarray(self.final_mesh.vertex_colors)

        # convert the mesh into Trimesh format for export purpose
        mesh_export = trimesh.Trimesh(
            vertices=vertices,
            faces=triangles,
            vertex_colors=vertex_colors,
            process=False,
        )

        # post-processing
        if self.cfg.Postprocessing.RM_DUPLICATES_AND_DEGENERATE_FACES:
            mesh_export.process()  # remove duplicate vertices, faces, degenerated faces and some default post-processing provided in Trimesh
        if self.cfg.Postprocessing.APPLY_LAPLACIAN_FILTER:
            trimesh.smoothing.filter_laplacian(mesh_export, iterations=3)
        if self.cfg.Visualization.VISUALIZE_MESH_RESULT:
            utils.visualize_mesh(mesh_export, "Result")

        # export the 3D model as obj and glb file
        # glb export is used for the Powerpoint slides because the color of obj file will not show due to Powerpoint unsupported format
        output_obj_path = os.path.join(self.cfg.ROOT_FOLDER, "final_mesh.obj")
        output_glb_path = os.path.join(self.cfg.ROOT_FOLDER, "final_mesh.glb")
        utils.export_mesh_as_obj(mesh_export, output_obj_path)
        utils.export_mesh_as_glb(mesh_export, output_glb_path)

        # extract the mesh area and show to user
        area = utils.compute_surface_area(mesh_export)
        print(f"Done! Saved to {output_obj_path}")
        print(f"Total Surface Area: {area:.2f} cm²")

    def run_all(self):
        self.load_data()
        self.run_registration()
        self.run_fusion()
        self.export_results()
