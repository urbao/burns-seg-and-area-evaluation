import open3d as o3d
import cv2
import numpy as np
import json
import os
from src import preprocessing

class Data_Loader:
    """
    The Data_Loader class allows user to load mask_file, depth_file, mata_file and convert the data to 3D point cloud
    """

    def __init__(
        self,
        mask_file_path,
        depth_file_path,
        meta_file_path,
        color_file_path,
        masked_only,
        bilateral_filter_depth_data,
    ):
        self.mask_file_path = mask_file_path
        self.depth_file_path = depth_file_path
        self.meta_file_path = (
            meta_file_path  # store the Intel RealSense Depth camera intrinsic params[]
        )
        self.color_file_path = color_file_path
        self.masked_only = masked_only  # if masked_only is set to True, only calculate the area of mask, otherwise, calculate the whole are of images
        self.bilateral_filter_depth_data = bilateral_filter_depth_data
        ## fx,fy: focal lengths of camera in pixels
        ## cx,cy: principal points(optical center) of the camera in pixels
        ## height, width: height and width of the depth and RGB images
        self.fx, self.fy, self.cx, self.cy, self.height, self.width = (
            self._load_intrinsics()
        )
        self.mask = self._loadmask()
        self.depth_image = self._load_depth()
        self.color_image = self._load_color()

    def _load_intrinsics(self):
        """Load intrinsic parameters from the metadata file."""
        with open(self.meta_file_path, "r") as f:
            params = json.load(f)
        fx = params["Intrinsics"]["Fx"]
        fy = params["Intrinsics"]["Fy"]
        cx = params["Intrinsics"]["PPx"]
        cy = params["Intrinsics"]["PPy"]
        h = params["FrameInfo"]["ResolutionY"]
        w = params["FrameInfo"]["ResolutionX"]
        return fx, fy, cx, cy, h, w

    def _loadmask(self):
        """Load the mask (binary image)."""
        if os.path.exists(self.mask_file_path):
            return cv2.imdecode(
                np.fromfile(self.mask_file_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
            )
        else:
            return None

    def _load_depth(self):
        """Load the depth image and apply preprocessing."""
        # 1. load the original data (uint16)
        depth_raw = np.fromfile(self.depth_file_path, dtype=np.uint16).reshape(
            (self.height, self.width)
        )
        
        if self.bilateral_filter_depth_data:
            depth_filtered = preprocessing.bilateral_filter(depth_raw, d=5, sigma_color=20, sigma_space=20)
        else:
            depth_filtered = depth_raw
        
        # 3. 單位轉換 (轉換為公尺)
        depth_meter = depth_filtered.astype(np.float32) / 10000.0
        
        # 4. 處理極值
        min_depth = 0.02
        max_depth = 0.30
        depth_meter[depth_meter > max_depth] = 0
        depth_meter[depth_meter < min_depth] = 0
        
        return depth_meter

    def _load_color(self):
        """Load the color image"""
        if self.color_file_path:
            img = cv2.imread(self.color_file_path)
            if img is not None:
                # Convert to RGB because Open3D uses RGB images
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return None

    def get_valid_point_clouds(self):
        """Extract valid 3D points from the depth image"""
        if self.masked_only:
            valid_indices = np.argwhere(self.mask > 0)
            valid_depth = self.depth_image[self.mask > 0]
        else:
            valid_indices = np.argwhere(self.depth_image > 0)
            valid_depth = self.depth_image[self.depth_image > 0]

        ### convert info from pixel coordinate to camera coordinate based on the equations
        x = (valid_indices[:, 1] - self.cx) * valid_depth / self.fx
        y = (valid_indices[:, 0] - self.cy) * valid_depth / self.fy
        z = valid_depth

        points = np.stack((x, y, z), axis=-1)  # Shape: (N, 3)

        ### get the colors and do normalization
        if self.color_image is not None:
            colors = self.color_image[valid_indices[:, 0], valid_indices[:, 1]]
            ### Normalize the image scale to 0~1 range due to the requirement for Open3D
            colors = colors.astype(np.float64) / 255.0
        else:
            ### if the color_image is None, then return a default gray color image
            colors = np.ones_like(points) * 0.5

        return points, colors

    def get_open3d_intrinsic(self):
        """Return the intrinsic coefficients"""
        return o3d.camera.PinholeCameraIntrinsic(
            self.width, self.height, self.fx, self.fy, self.cx, self.cy
        )

    def get_intrinsics_matrix(self):
        """Return the 3x3 intrinsic matrix(Numpy)"""
        return np.array([[self.fx, 0, self.cx],
                         [0, self.fy, self.cy],
                         [0, 0, 1]])

    def get_resolution(self):
        """Return the width and height of depth data"""
        return (self.width, self.height)

    def get_depth_image_o3d(self):
        """Return a Masked Open3D Image format depth image"""
        #  Copy a deth image to prevent unexpected modification
        depthmasked = self.depth_image.copy()

        # Apply the mask iff the masked_only is set to True
        if self.masked_only:
            # set the mask to 0 for the background
            depthmasked[self.mask == 0] = 0

        # Convert to the Open3d expected float32 dtype
        return o3d.geometry.Image(depthmasked.astype(np.float32))

    def get_color_image_o3d(self):
        """
        Return the color image as an Open3D Image object.
        Applies mask if self.masked_only is True.
        """
        if self.color_image is not None:
            color_temp = self.color_image.copy()

            if self.masked_only:
                color_temp[self.mask == 0] = 0

            return o3d.geometry.Image(color_temp.astype(np.uint8))
        # if the color image is None, make sure at least a black image is returned
        else:
            h, w = self.depth_image.shape
            black_img = np.zeros((h, w, 3), dtype=np.uint8)
            return o3d.geometry.Image(black_img)
