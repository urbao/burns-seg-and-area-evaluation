import os
import csv
import argparse
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    print("pandas not found. Attempting to install pandas and openpyxl...")
    import subprocess
    import sys

    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "pandas", "openpyxl"]
        )
        import pandas as pd
    except Exception as e:
        print(f"Failed to install pandas: {e}")
        print(
            "Please install pandas and openpyxl manually: pip install pandas openpyxl"
        )
        sys.exit(1)


def get_model_info(row, run_folder_name):
    model = row.get("model", "").lower()
    metric_method = row.get("metric_method", "")
    
    # Extract metric_method from folder name if missing in row
    if not metric_method:
        method_candidates = [
            "wra_lsfs", "ra_lsfs", "lsfs",
            "wra_lsf", "ra_lsf", "lsf",
            "ra_pool_med", "pool_med",
            "ra_per_img_med", "per_img_med",
            "ra_global_med", "global_med"
        ]
        for mm in method_candidates:
            if mm in run_folder_name.lower():
                metric_method = mm
                break
        if not metric_method:
            metric_method = "pool_med"
            
    scaling_mode = row.get("scaling_mode", "")
    if not scaling_mode:
        if "per_view" in run_folder_name.lower():
            scaling_mode = "per_view"
        else:
            scaling_mode = "global"

    run_lower = run_folder_name.lower()
    if "dust3r" in model or "dust3r" in run_lower:
        return "dust3r", metric_method, scaling_mode
    elif "mast3r" in model or "mast3r" in run_lower:
        return "mast3r", metric_method, scaling_mode
    elif "pow3r" in model or "pow3r" in run_lower:
        if "noc2f" in run_lower or "no_c2f" in model:
            return "pow3r_no_c2f", metric_method, scaling_mode
        else:
            return "pow3r_c2f", metric_method, scaling_mode
    return None, None, None


def style_worksheet(worksheet, df, right_align_ends=None):
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    
    header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="2C3E50", end_color="2C3E50", fill_type="solid")
    data_font = Font(name="Segoe UI", size=10)
    zebra_fill = PatternFill(start_color="F8F9FA", end_color="F8F9FA", fill_type="solid")
    thin_border = Border(
        left=Side(style="thin", color="E0E0E0"),
        right=Side(style="thin", color="E0E0E0"),
        top=Side(style="thin", color="E0E0E0"),
        bottom=Side(style="thin", color="E0E0E0"),
    )
    align_left = Alignment(horizontal="left", vertical="center")
    align_right = Alignment(horizontal="right", vertical="center")
    align_center = Alignment(horizontal="center", vertical="center")
    
    # 1. Style headers
    for col_num in range(1, len(df.columns) + 1):
        cell = worksheet.cell(row=1, column=col_num)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = align_center
        cell.border = thin_border
        
    # 2. Style data cells
    for row_num in range(2, len(df) + 2):
        is_even = row_num % 2 == 0
        for col_num in range(1, len(df.columns) + 1):
            cell = worksheet.cell(row=row_num, column=col_num)
            cell.font = data_font
            cell.border = thin_border
            if is_even:
                cell.fill = zebra_fill
                
            col_name = df.columns[col_num - 1]
            aligned = False
            
            # Custom right alignment suffixes
            if right_align_ends:
                for suffix in right_align_ends:
                    if col_name.endswith(suffix):
                        cell.alignment = align_right
                        if "time" in col_name:
                            cell.number_format = "0.00"
                        else:
                            cell.number_format = "0.000"
                        aligned = True
                        break
            
            if not aligned:
                # Default alignments by column category
                col_lower = col_name.lower()
                if col_name in ["wound_code", "wound_folder", "Model", "Metric Recovery Method", "model", "metric_method", "Wound Code", "Wound Folder"]:
                    cell.alignment = align_left
                elif any(x in col_lower for x in ["abs_rel", "rmse", "delta", "abs rel", "error"]):
                    cell.alignment = align_right
                    cell.number_format = "0.0000"
                elif "time" in col_lower:
                    cell.alignment = align_right
                    cell.number_format = "0.00"
                elif "area" in col_lower:
                    cell.alignment = align_right
                    cell.number_format = "0.000"
                else:
                    cell.alignment = align_center
                    
    worksheet.row_dimensions[1].height = 28
    for row_num in range(2, len(df) + 2):
        worksheet.row_dimensions[row_num].height = 20
        
    # Auto-adjust column widths
    for col in worksheet.columns:
        max_len = 0
        for cell in col:
            val_str = str(cell.value or "")
            if len(val_str) > max_len:
                max_len = len(val_str)
        col_letter = col[0].column_letter
        worksheet.column_dimensions[col_letter].width = max(max_len + 4, 12)


def collect_results(root_dir, output_file=None):
    root_path = Path(root_dir)
    if not root_path.exists():
        print(f"Error: Root directory '{root_dir}' does not exist.")
        return

    print(f"Scanning for results in: {root_path.resolve()}")

    raw_records = []

    for wound_dir in sorted(root_path.iterdir()):
        if not wound_dir.is_dir():
            continue

        results_dir = wound_dir / "results"
        if not results_dir.exists() or not results_dir.is_dir():
            continue

        wound_folder_name = wound_dir.name
        parts = wound_folder_name.split("_")
        if len(parts) > 1:
            wound_code = "_".join(parts[:-1])
        else:
            wound_code = wound_folder_name

        for run_dir in sorted(results_dir.iterdir()):
            if not run_dir.is_dir():
                continue

            csv_path = run_dir / "results.csv"
            if csv_path.exists() and csv_path.is_file():
                try:
                    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            model_key, metric_method, scaling_mode = get_model_info(
                                row, run_dir.name
                            )
                            if not model_key:
                                continue

                            tsdf_area = float(row["TSDF_area"]) if row.get("TSDF_area") else None
                            abs_rel = float(row["mean_abs_rel"]) if row.get("mean_abs_rel") else None
                            rmse = float(row["mean_rmse"]) if row.get("mean_rmse") else None
                            delta_1 = float(row["mean_delta_1"]) if row.get("mean_delta_1") else None
                            delta_2 = float(row["mean_delta_2"]) if row.get("mean_delta_2") else None
                            delta_3 = float(row["mean_delta_3"]) if row.get("mean_delta_3") else None
                            exec_time = float(row["execution_time"]) if row.get("execution_time") else None

                            raw_records.append({
                                "wound_code": wound_code,
                                "wound_folder": wound_folder_name,
                                "model": model_key,
                                "metric_method": metric_method,
                                "scaling_mode": scaling_mode,
                                "TSDF_area": tsdf_area,
                                "abs_rel": abs_rel,
                                "rmse": rmse,
                                "delta_1": delta_1,
                                "delta_2": delta_2,
                                "delta_3": delta_3,
                                "execution_time": exec_time,
                            })
                except Exception as e:
                    print(f"Error reading {csv_path}: {e}")

    if not raw_records:
        print(
            "No results found to collect. Please make sure experiments have run and generated results.csv files."
        )
        return

    # Convert raw records list to DataFrame
    df_raw = pd.DataFrame(raw_records)

    # 1. Part 1: Evaluation Summary (Model + Method averages across all wounds)
    df_eval = df_raw.dropna(subset=["abs_rel", "rmse", "delta_1", "delta_2", "delta_3"])
    if not df_eval.empty:
        summary_df = df_eval.groupby(["model", "metric_method"]).agg({
            "abs_rel": "mean",
            "rmse": "mean",
            "delta_1": "mean",
            "delta_2": "mean",
            "delta_3": "mean"
        }).reset_index()
        summary_df.columns = [
            "Model",
            "Metric Recovery Method",
            "Average Abs Rel",
            "Average RMSE (m)",
            "Average delta < 1.25",
            "Average delta < 1.25^2",
            "Average delta < 1.25^3"
        ]
    else:
        summary_df = pd.DataFrame(columns=[
            "Model",
            "Metric Recovery Method",
            "Average Abs Rel",
            "Average RMSE (m)",
            "Average delta < 1.25",
            "Average delta < 1.25^2",
            "Average delta < 1.25^3"
        ])

    # Sort evaluation summary to keep dust3r, mast3r, pow3r grouped nicely
    summary_df = summary_df.sort_values(by=["Model", "Metric Recovery Method"]).reset_index(drop=True)

    # 2. Part 2: Calculated Area and Execution Time per wound
    wound_pivot = {}
    for rec in raw_records:
        wkey = (rec["wound_code"], rec["wound_folder"])
        if wkey not in wound_pivot:
            wound_pivot[wkey] = {
                "wound_code": rec["wound_code"],
                "wound_folder": rec["wound_folder"]
            }
        suffix = f"{rec['model']}_{rec['metric_method']}"
        wound_pivot[wkey][f"{suffix}_TSDF_area"] = rec["TSDF_area"]
        wound_pivot[wkey][f"{suffix}_time"] = rec["execution_time"]
    
    area_time_df = pd.DataFrame(list(wound_pivot.values()))
    area_time_df = area_time_df.sort_values(by=["wound_code", "wound_folder"]).reset_index(drop=True)

    # Reorder columns: wound_code, wound_folder, then all area columns, then all time columns
    cols = list(area_time_df.columns)
    base_cols = ["wound_code", "wound_folder"]
    area_cols = sorted([c for c in cols if c.endswith("_TSDF_area")])
    time_cols = sorted([c for c in cols if c.endswith("_time")])
    final_cols = base_cols + area_cols + time_cols
    area_time_df = area_time_df.reindex(columns=[c for c in final_cols if c in area_time_df.columns])

    # 3. Part 3: Detailed Flat Per-Wound Evaluation Metrics
    eval_details_df = df_raw[[
        "wound_code", "wound_folder", "model", "metric_method",
        "abs_rel", "rmse", "delta_1", "delta_2", "delta_3",
        "TSDF_area", "execution_time"
    ]].copy()
    eval_details_df.columns = [
        "Wound Code", "Wound Folder", "Model", "Metric Recovery Method",
        "Abs Rel", "RMSE (m)", "delta < 1.25", "delta < 1.25^2", "delta < 1.25^3",
        "Calculated Area (m^2)", "Execution Time (s)"
    ]
    eval_details_df = eval_details_df.sort_values(by=["Wound Code", "Wound Folder", "Model", "Metric Recovery Method"]).reset_index(drop=True)

    if output_file is None:
        output_file = root_path / "combined_results.xlsx"
    else:
        output_file = Path(output_file)

    try:
        import openpyxl
        with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
            # Sheet 1: Evaluation Summary
            summary_df.to_excel(writer, index=False, sheet_name="Evaluation Summary")
            style_worksheet(writer.sheets["Evaluation Summary"], summary_df)

            # Sheet 2: Area and Time Details
            area_time_df.to_excel(writer, index=False, sheet_name="Area and Time Details")
            style_worksheet(writer.sheets["Area and Time Details"], area_time_df,
                            right_align_ends=["_TSDF_area", "_time"])

            # Sheet 3: Per-Wound Evaluation Details
            eval_details_df.to_excel(writer, index=False, sheet_name="Per-Wound Evaluation Details")
            style_worksheet(writer.sheets["Per-Wound Evaluation Details"], eval_details_df)

        print(f"Successfully aggregated and saved to styled Excel: {output_file.resolve()}")
    except Exception as e:
        print(f"Warning: Excel styling failed due to: {e}. Saving plain Excel...")
        try:
            with pd.ExcelWriter(output_file) as writer:
                summary_df.to_excel(writer, index=False, sheet_name="Evaluation Summary")
                area_time_df.to_excel(writer, index=False, sheet_name="Area and Time Details")
                eval_details_df.to_excel(writer, index=False, sheet_name="Per-Wound Evaluation Details")
            print(f"Successfully saved to plain Excel: {output_file.resolve()}")
        except Exception as ex:
            csv_fallback = output_file.with_suffix(".csv")
            df_raw.to_csv(csv_fallback, index=False)
            print(f"Excel save failed: {ex}. Saved raw results to CSV fallback: {csv_fallback.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect Burns3D multi-view experiment results into a styled Excel workbook."
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        default="./data/multi_frames/sim_wounds",
        help="Root directory containing wound folders",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output XLSX file path (default: <root_dir>/combined_results.xlsx)",
    )
    args = parser.parse_args()

    collect_results(args.root_dir, args.output)
