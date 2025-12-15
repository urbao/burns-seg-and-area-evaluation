import os
from tqdm import tqdm
from src import utils, data_loader, preprocessing
from src.algorithms import delaunay, poisson, ball_pivoting


def iterate_folders(root_folder, result_file, saved_obj, masked_only):
    header = [
        "folder",
        "delaunay_area",
        "poisson_area",
        "ballpivot_area",
        "delaunay_time",
        "poisson_time",
        "ballpivot_time",
    ]
    csv_data = [header]

    # First, collect all valid folders
    valid_dirs = []
    for dirpath, dirnames, filenames in os.walk(root_folder):
        if "depth.raw" in filenames and "Depth_Mask.png" in filenames:
            valid_dirs.append(dirpath)

    # Iterate with progress bar
    for dirpath in tqdm(
        valid_dirs,
        desc="Processing folders",
        ncols=100,
        dynamic_ncols=True,
        leave=True,
        ascii=True,
    ):
        try:
            # Load files
            mask_file = os.path.join(dirpath, "Depth_Mask.png")
            depth_file = os.path.join(dirpath, "depth.raw")
            meta_file = os.path.join(dirpath, "metaData.json")
            loader = data_loader.Data_Loader(
                mask_file, depth_file, meta_file, masked_only
            )

            # Point cloud preprocessing
            points = loader.get_valid_point_clouds()
            points = preprocessing.statistical_outliers_filter(
                points=points, k=50, alpha=1.5
            )
            points = preprocessing.bilateral_smoothing(
                points=points, sigma_s=0.1, sigma_r=0.05
            )

            # Delaunay
            delaunayTriangulation = delaunay.DelaunayTriangulation(points=points)
            delaunay_mesh, delaunay_time = delaunayTriangulation.generate_mesh()
            delaunay_area = utils.compute_surface_area(mesh=delaunay_mesh)
            if saved_obj:
                utils.export_mesh(
                    mesh=delaunay_mesh,
                    output_path=os.path.join(dirpath, "Delaunay_mesh.obj"),
                )

            # Poisson
            poissonSurface = poisson.PoissonSurfaceReconstruction(points=points)
            poisson_mesh, poisson_time = poissonSurface.generate_mesh(depth=9)
            poisson_area = utils.compute_surface_area(mesh=poisson_mesh)
            if saved_obj:
                utils.export_mesh(
                    mesh=poisson_mesh,
                    output_path=os.path.join(dirpath, "Poisson_mesh.obj"),
                )

            # Ball Pivoting
            ballPivoting = ball_pivoting.BallPivotingAlgorithm(points=points)
            ballPivot_mesh, ballPivot_time = ballPivoting.generate_mesh()
            ballPivot_area = utils.compute_surface_area(mesh=ballPivot_mesh)
            if saved_obj:
                utils.export_mesh(
                    mesh=ballPivot_mesh,
                    output_path=os.path.join(dirpath, "BallPivot_mesh.obj"),
                )

            # Save row
            row = [
                os.path.relpath(dirpath, root_folder),
                round(delaunay_area, 3),
                round(poisson_area, 3),
                round(ballPivot_area, 3),
                round(delaunay_time, 3),
                round(poisson_time, 3),
                round(ballPivot_time, 3),
            ]
            csv_data.append(row)

        except Exception as e:
            print(f"Error processing {dirpath}: {e}")

    utils.export_csv(filename=result_file, csv_data=csv_data)
    print(f"Results saved to {result_file}")


### masked_only: flag represents whether only calculates masked area and generate masked mesh or not
### (if masked_only is set to False, might causing long calculation time, only using it with low-resolution or related-simple surface)
root_folder = r"./data/10x10_square"
result_file = r"./data/10x10_square/result.csv"
iterate_folders(
    root_folder=root_folder, result_file=result_file, saved_obj=True, masked_only=True
)
