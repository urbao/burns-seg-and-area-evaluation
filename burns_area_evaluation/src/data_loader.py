import cv2
import numpy as np
import json

class Data_Loader:
    '''
    The Data_Loader class allows user to load mask_file, depth_file, mata_file and convert the data to 3D point cloud
    '''
    def __init__(self, mask_file_path, depth_file_path, meta_file_path, masked_only):
        self.mask_file_path = mask_file_path 
        self.depth_file_path = depth_file_path
        self.meta_file_path = meta_file_path # store the Intel RealSense Depth camera intrinsic params[]
        self.masked_only = masked_only  # if masked_only is set to True, only calculate the area of mask, otherwise, calculate the whole are of images
        ## fx,fy: focal lengths of camera in pixels
        ## cx,cy: principal points(optical center) of the camera in pixels 
        ## height, width: height and width of the depth and RGB images
        self.fx, self.fy, self.cx, self.cy, self.height, self.width = self._load_intrinsics()
        self.mask = self._load_mask()
        self.depth_image = self._load_depth()

    def _load_intrinsics(self):
        """Load intrinsic parameters from the metadata file."""
        with open(self.meta_file_path, 'r') as f:
            params = json.load(f)
        fx = params['Intrinsics']['Fx']
        fy = params['Intrinsics']['Fy']
        cx = params['Intrinsics']['PPx']
        cy = params['Intrinsics']['PPy']
        h = params['FrameInfo']['ResolutionY']
        w = params['FrameInfo']['ResolutionX']
        return fx, fy, cx, cy, h, w
    
    def _load_mask(self):
        """Load the mask (binary image)."""
        return cv2.imdecode(np.fromfile(self.mask_file_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)

    def _load_depth(self):
        """Load the depth image."""
        depth = np.fromfile(self.depth_file_path, dtype=np.uint16).reshape((self.height, self.width)) / 10000.0  # Convert to meters
        min_depth = 0.07  # Minimum allowable depth in meters
        max_depth = 0.25  # Maximum allowable depth in meters
        depth[depth > max_depth] = 0  # Replace extreme values
        depth[depth < min_depth] = 0  # Ignore near-zero values
        return depth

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
        return points