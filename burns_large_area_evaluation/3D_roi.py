from src.roi_tools import *

roi = ROITools(mesh_filepath="./data/10x10_square/trial1/final_mesh.obj", mode="3D")

roi.run_roi_process()
