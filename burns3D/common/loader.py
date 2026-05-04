import cv2
import numpy as np
import json
from PIL import Image
from pathlib import Path

class Loader:
    """
    A unified data loader for both single-frame and multi-view datasets.
    Provides lists of RGB, Mask, and Depth data for downstream processing.
    """

    def __init__(self):
        # Camera intrinsics (usually shared across all views in a capture session)
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.height = None
        self.width = None

        # Data lists
        self.rgbs = []
        self.masks = []
        self.depths = []

        self.masked_only = True

    def load_captured_data(self, root_dir, depth_scale=0.0001, target_size=None, fx=None, fy=None, cx=None, cy=None, masked_only=True):
        """
        Recursive loader that scans root_dir for all view folders.
        A view folder is any directory containing required sensor data (mask + depth).
        """
        import os
        self.masked_only = masked_only
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy

        root_path = Path(root_dir)
        if not root_path.exists():
            print(f"Error: Path {root_dir} does not exist.")
            return [], [], [], []

        # Reset lists
        self.rgbs = []
        self.masks = []
        self.depths = []

        # 1. Identify "view folders" recursively
        view_folders = []
        for dirpath, dirnames, filenames in os.walk(root_dir):
            if self._check_view_files(filenames):
                view_folders.append(Path(dirpath))
                # Stop recursing into subdirectories of a view folder
                dirnames[:] = [] 

        if not view_folders:
            print(f"Warning: No valid view data found in {root_dir}")
            return [], [], [], []
            
        view_folders.sort()

        # 2. Load data from each folder
        rgb_paths = []
        mask_paths = []
        depth_paths = []
        for folder in view_folders:
            # Find files
            rgb_path = next(folder.glob("color.png"), next(folder.glob("depth_rgb.png"), next(folder.glob("color.jpg"), None)))
            mask_path = next(folder.glob("Depth_Mask.png"), next(folder.glob("mask.png"), None))
            depth_path = next(folder.glob("depth.raw"), next(folder.glob("depth_img.png"), None))
            meta_path = folder / "metaData.json"

            # Priority 1: Load intrinsics from meta file if available and not manually provided
            if meta_path.exists() and (self.fx is None):
                self._load_meta_intrinsics(meta_path)

            # Load images
            rgb = self._load_rgb(rgb_path)
            mask = self._load_mask(mask_path)
            depth = self._load_depth(depth_path, depth_scale)

            # Apply resizing if requested
            if target_size:
                tw, th = target_size
                if rgb is not None: rgb = cv2.resize(rgb, (tw, th))
                if depth is not None: depth = cv2.resize(depth, (tw, th), interpolation=cv2.INTER_NEAREST)
                if mask is not None: 
                    # Resize as uint8 then convert back to bool
                    mask_u8 = cv2.resize(mask.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST)
                    mask = mask_u8 > 0

            self.rgbs.append(rgb)
            self.masks.append(mask)
            self.depths.append(depth)
            if rgb_path:
                rgb_paths.append(str(rgb_path))
            if mask_path:
                mask_paths.append(str(mask_path))
            if depth_path:
                depth_paths.append(str(depth_path))

        # Update resolution based on first loaded depth map
        if self.depths and self.depths[0] is not None:
            self.height, self.width = self.depths[0].shape

        # print log for debugging purpose
        print(f"[Log] Load data {len(rgb_paths)} folders")

        return self.rgbs, self.masks, self.depths, rgb_paths

    def load_auxiliary_data(self, dust3r_imgs, depth_scale=0.0001):
        """
        Injects depth and mask data into a list of DUSt3R image dictionaries.
        
        Args:
            dust3r_imgs: List of dictionaries returned by dust3r.utils.image.load_images()
            depth_scale: Scaling factor for depth conversion
        """
        import torch
        for i, img_dict in enumerate(dust3r_imgs):
            if i >= len(self.depths):
                break

            if img_dict['img'].ndim == 3:
                img_dict['img'] = img_dict['img'].unsqueeze(0)
            
            # Match resolution of the dust3r image (H, W)
            target_h, target_w = img_dict['img'].shape[-2:]

            # make sure the `true_shape` is [B, 2] format for Pow3R Rays generation
            img_dict['true_shape'] = torch.tensor([[int(target_h), int(target_w)]])
            img_dict['idx'] = torch.tensor([i])
            # Prepare Depth
            d = self.depths[i]
            if d.shape != (target_h, target_w):
                d = cv2.resize(d, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            img_dict['depthmap'] = torch.from_numpy(d).float().view(1, target_h, target_w)
            
            # Prepare Mask
            m = self.masks[i]
            if m is not None:
                if m.shape != (target_h, target_w):
                    # Ensure bool -> uint8 -> resize -> bool
                    m_u8 = cv2.resize(m.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST)
                    m = m_u8 > 0
                img_dict['valid_mask'] = torch.from_numpy(m).view(1, target_h, target_w)
            
            # Prepare Intrinsics
            K = self.get_intrinsics()
            if K is not None:
                # We need the original resolution to scale correctly
                K_scaled = self.rescale_intrinsics(K, self.width, self.height, target_w, target_h)
                img_dict['camera_intrinsics'] = torch.from_numpy(K_scaled).float().unsqueeze(0)
        
        return dust3r_imgs

    def get_fx(self): return self.fx
    def get_fy(self): return self.fy
    def get_cx(self): return self.cx
    def get_cy(self): return self.cy

    def get_intrinsics(self):
        """Returns the 3x3 camera intrinsics matrix."""
        if self.fx is None or self.fy is None or self.cx is None or self.cy is None:
            return None
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float32)

    def rescale_intrinsics(self, K, original_w, original_h, target_w, target_h):
        """Rescale the intrinsics matrix K based on image resolution change."""
        if K is None: return None
        scale_x = target_w / original_w
        scale_y = target_h / original_h
        K_scaled = K.copy()
        K_scaled[0, 0] *= scale_x
        K_scaled[1, 1] *= scale_y
        K_scaled[0, 2] *= scale_x
        K_scaled[1, 2] *= scale_y
        return K_scaled

    def get_valid_point_clouds(self):
        """Returns a list of (points, colors) for all loaded views."""
        results = []
        for d, m, r in zip(self.depths, self.masks, self.rgbs):
            pts, cls = self._compute_point_cloud(d, m, r)
            results.append((pts, cls))
        return results

    # Internal helper methods
    def _check_view_files(self, filenames):
        """Helper to check if a list of filenames contains required sensor data."""
        filenames = [f.lower() for f in filenames]
        has_mask = any("mask" in f or "depth_mask" in f for f in filenames)
        has_depth = any(f.endswith(".raw") or "depth_img" in f for f in filenames)
        return has_mask and has_depth

    def _is_view_folder(self, path):
        """Heuristic to check if a folder contains required sensor data."""
        filenames = [f.name for f in path.iterdir() if f.is_file()]
        return self._check_view_files(filenames)

    def _load_meta_intrinsics(self, meta_file_path):
        with open(meta_file_path, "r") as f:
            params = json.load(f)
        self.fx = params["Intrinsics"]["Fx"]
        self.fy = params["Intrinsics"]["Fy"]
        self.cx = params["Intrinsics"]["PPx"]
        self.cy = params["Intrinsics"]["PPy"]
        self.height = params["FrameInfo"]["ResolutionY"]
        self.width = params["FrameInfo"]["ResolutionX"]

    def _load_rgb(self, path):
        if path and path.exists():
            img = cv2.imread(str(path))
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return None

    def _load_mask(self, path):
        if not path or not path.exists(): return None
        mask_data = np.fromfile(str(path), dtype=np.uint8)
        mask = cv2.imdecode(mask_data, cv2.IMREAD_GRAYSCALE)
        return (mask > 127) if mask is not None else None

    def _load_depth(self, path, depth_scale):
        if not path or not path.exists(): return None
        if path.suffix.lower() == ".raw":
            h = self.height if self.height else 720
            w = self.width if self.width else 1280
            depth = np.fromfile(str(path), dtype=np.uint16)
            try:
                depth = depth.reshape((h, w)).astype(np.float32) * depth_scale
            except ValueError:
                return None
        else:
            depth_img = Image.open(path)
            depth = np.array(depth_img, dtype=np.float32)
            if depth.ndim == 3: depth = depth[:, :, 0]
            depth = depth * depth_scale
        return depth

    def _compute_point_cloud(self, depth, mask, rgb):
        if depth is None: return [], []
        # mask is already bool from _load_mask
        if self.masked_only and mask is not None:
            valid_indices = np.argwhere(mask)
            valid_depth = depth[mask]
        else:
            valid_indices = np.argwhere(depth > 0)
            valid_depth = depth[depth > 0]

        if len(valid_depth) == 0 or self.fx is None:
            return np.zeros((0, 3)), np.zeros((0, 3))

        if self.cx == None or self.cy == None:
            print(f"Warning: No valid intrinsics is defined.")
            return [], []

        x = (valid_indices[:, 1] - self.cx) * valid_depth / self.fx
        y = (valid_indices[:, 0] - self.cy) * valid_depth / self.fy
        z = valid_depth
        points = np.stack((x, y, z), axis=-1)

        colors = None
        if rgb is not None:
            rows, cols = valid_indices[:, 0], valid_indices[:, 1]
            rows = np.clip(rows, 0, rgb.shape[0] - 1)
            cols = np.clip(cols, 0, rgb.shape[1] - 1)
            colors = rgb[rows, cols].astype(np.float64) / 255.0
        return points, colors
