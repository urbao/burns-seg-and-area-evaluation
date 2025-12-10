import open3d as o3d
import numpy as np


class TSDFFusion:
    def __init__(self, voxel_size=0.002, sdf_trunc=0.01, use_gpu=False):
        """
        初始化 TSDF Fusion
        use_gpu (bool): 是否使用 GPU 加速 (Tensor API)
        """
        self.voxel_size = voxel_size
        self.sdf_trunc = sdf_trunc
        self.use_gpu = use_gpu
        self.device = (
            o3d.core.Device("CUDA:0")
            if (use_gpu and o3d.core.cuda.is_available())
            else o3d.core.Device("CPU:0")
        )

        if self.use_gpu:
            if not o3d.core.cuda.is_available():
                print("Warning: GPU requested but not available. Falling back to CPU.")
                self.use_gpu = False
                self.device = o3d.core.Device("CPU:0")
            else:
                print(f"Initialized TSDF Volume on GPU ({self.device})")
                # GPU 模式: VoxelBlockGrid
                self.volume = o3d.t.geometry.VoxelBlockGrid(
                    attr_names=("tsdf", "weight", "color"),
                    attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
                    attr_channels=((1), (1), (3)),
                    voxel_size=self.voxel_size,
                    block_resolution=16,
                    block_count=50000,
                    device=self.device,
                )

        if not self.use_gpu:
            print("Initialized TSDF Volume on CPU (Legacy)")
            # CPU 模式: ScalableTSDFVolume
            self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
                voxel_length=self.voxel_size,
                sdf_trunc=self.sdf_trunc,
                color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,  # 支援顏色
            )

    def integrate(
        self,
        depth_image_legacy,
        color_image_legacy,  # [新增] 傳入 Open3D Color Image
        intrinsic_legacy,
        extrinsic,
        depth_scale=10000.0,
        depth_trunc=0.3,
    ):
        """
        整合單幀影像 (自動處理 GPU/CPU 資料轉換)
        """
        if self.use_gpu:
            # --- GPU 流程 ---
            depth_np = np.asarray(depth_image_legacy)
            depth_tensor = o3d.t.geometry.Image(
                o3d.core.Tensor(depth_np, device=self.device)
            )

            # [修改] 處理顏色
            # Open3D Tensor TSDF 預期顏色為 Float32 (0.0~1.0)
            color_np = np.asarray(color_image_legacy)
            if color_np.dtype == np.uint8:
                color_np = color_np.astype(np.float32) / 255.0

            color_tensor = o3d.t.geometry.Image(
                o3d.core.Tensor(color_np, device=self.device)
            )

            intrinsic_tensor = o3d.core.Tensor(
                intrinsic_legacy.intrinsic_matrix,
                dtype=o3d.core.float64,
                device=o3d.core.Device("CPU:0"),
            )

            extrinsic_inv = np.linalg.inv(extrinsic)
            extrinsic_tensor = o3d.core.Tensor(
                extrinsic_inv, 
                dtype=o3d.core.float64, 
                device=o3d.core.Device("CPU:0")
            )

            frustum_block_coords = self.volume.compute_unique_block_coordinates(
                depth_tensor,
                intrinsic_tensor,
                extrinsic_tensor,
                depth_scale,
                depth_trunc,
            )
            self.volume.integrate(
                frustum_block_coords,
                depth_tensor,
                color_tensor,
                intrinsic_tensor,
                intrinsic_tensor,
                extrinsic_tensor,
                depth_scale,
                depth_trunc,
            )

        else:
            # --- CPU 流程 (Legacy) ---
            # [修改] 使用傳入的 color_image_legacy
            # CPU TSDF 預期 RGB8 (uint8)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_image_legacy,
                depth_image_legacy,
                depth_scale=depth_scale,
                depth_trunc=depth_trunc,
                convert_rgb_to_intensity=False,
            )
            self.volume.integrate(rgbd, intrinsic_legacy, np.linalg.inv(extrinsic))

    def extract_mesh(self):
        """提取 Mesh 並統一回傳 Legacy 格式"""
        if self.use_gpu:
            mesh_tensor = self.volume.extract_triangle_mesh()
            mesh_legacy = mesh_tensor.to_legacy()
        else:
            mesh_legacy = self.volume.extract_triangle_mesh()

        mesh_legacy.compute_vertex_normals()
        return mesh_legacy
