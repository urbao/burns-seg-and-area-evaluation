from tqdm import tqdm
import open3d as o3d

from src.strategies.reconstruction_strategy import ReconstructionStrategy
from src import tsdf_fusion

class TSDFStrategy(ReconstructionStrategy):
    def run(self, pipeline):
        print(f"Starting TSDF Fusion (GPU={pipeline.use_gpu})...")
        tsdf_solver = tsdf_fusion.TSDFFusion(
            voxel_size=pipeline.cfg.General.VOXEL_SIZE,
            sdf_trunc=pipeline.cfg.General.SDF_TRUNC,
            use_gpu=pipeline.use_gpu,
        )
        intrinsic = pipeline.loaders[0].get_open3d_intrinsic()

        for node_idx, pcd_idx in enumerate(
            tqdm(pipeline.accepted_indices, desc="Integrating TSDF")
        ):
            loader = pipeline.loaders[pcd_idx]
            extrinsic = pipeline.pose_graph.nodes[node_idx].pose
            depth_img = loader.get_depth_image_o3d()
            color_img = loader.get_color_image_o3d()
            tsdf_solver.integrate(
                depth_img, color_img, intrinsic, extrinsic, depth_scale=1.0
            )

        pipeline.final_mesh = tsdf_solver.extract_mesh()
