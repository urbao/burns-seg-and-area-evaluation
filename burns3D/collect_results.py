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
    metric_method = row.get("metric_method", "median")
    scaling_mode = row.get("scaling_mode", "global")
    run_lower = run_folder_name.lower()

    if "dust3r" in model or "dust3r" in run_lower:
        return "dust3r", metric_method, scaling_mode
    elif "mast3r" in model or "mast3r" in run_lower:
        return "mast3r", metric_method, scaling_mode
    elif "pow3r" in model or "pow3r" in run_lower:
        if "noc2f" in run_lower or "no_c2f" in model:
            return "pow3r_no_c2f", metric_method, scaling_mode
        elif "c2f" in run_lower or "c2f" in model:
            return "pow3r_c2f", metric_method, scaling_mode
        else:
            return "pow3r_no_c2f", metric_method, scaling_mode
    return None, None, None


def collect_results(root_dir, output_file=None):
    root_path = Path(root_dir)
    if not root_path.exists():
        print(f"Error: Root directory '{root_dir}' does not exist.")
        return

    print(f"Scanning for results in: {root_path.resolve()}")

    rows = []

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

        folder_data = {"wound_code": wound_code, "wound_folder": wound_folder_name}

        model_data = {}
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

                            tsdf_area = row.get("TSDF_area", None)
                            exec_time = row.get("execution_time", None)

                            key = (model_key, metric_method, scaling_mode)
                            model_data[key] = {
                                "TSDF_area": tsdf_area,
                                "execution_time": exec_time,
                            }
                except Exception as e:
                    print(f"Error reading {csv_path}: {e}")

        if not model_data:
            continue

        model_items = sorted(model_data.items())

        for (model_key, mm, sm), data in model_items:
            if model_key == "pow3r_c2f":
                col_suffix = f"{mm}_{sm}"
            else:
                col_suffix = None

            key = f"{model_key}_{col_suffix}_" if col_suffix else f"{model_key}_"
            folder_data[f"{key}TSDF_area"] = data["TSDF_area"]

        for (model_key, mm, sm), data in model_items:
            if model_key == "pow3r_c2f":
                col_suffix = f"{mm}_{sm}"
            else:
                col_suffix = None

            key = f"{model_key}_{col_suffix}_" if col_suffix else f"{model_key}_"
            folder_data[f"{key}time"] = data["execution_time"]

        rows.append(folder_data)

    if not rows:
        print(
            "No results found to collect. Please make sure experiments have run and generated results.csv files."
        )
        return

    df = pd.DataFrame(rows)
    df = df.sort_values(by=["wound_code", "wound_folder"]).reset_index(drop=True)

    numeric_cols = [
        col for col in df.columns if col not in ("wound_code", "wound_folder")
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if output_file is None:
        output_file = root_path / "combined_results.xlsx"
    else:
        output_file = Path(output_file)

    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

        with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="All Results")

            workbook = writer.book
            worksheet = writer.sheets["All Results"]

            header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
            header_fill = PatternFill(
                start_color="2C3E50", end_color="2C3E50", fill_type="solid"
            )
            data_font = Font(name="Segoe UI", size=10)
            zebra_fill = PatternFill(
                start_color="F8F9FA", end_color="F8F9FA", fill_type="solid"
            )
            thin_border = Border(
                left=Side(style="thin", color="E0E0E0"),
                right=Side(style="thin", color="E0E0E0"),
                top=Side(style="thin", color="E0E0E0"),
                bottom=Side(style="thin", color="E0E0E0"),
            )
            align_left = Alignment(horizontal="left", vertical="center")
            align_right = Alignment(horizontal="right", vertical="center")
            align_center = Alignment(horizontal="center", vertical="center")

            for col_num in range(1, len(df.columns) + 1):
                cell = worksheet.cell(row=1, column=col_num)
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = align_center
                cell.border = thin_border

            for row_num in range(2, len(df) + 2):
                is_even = row_num % 2 == 0
                for col_num in range(1, len(df.columns) + 1):
                    cell = worksheet.cell(row=row_num, column=col_num)
                    cell.font = data_font
                    cell.border = thin_border
                    if is_even:
                        cell.fill = zebra_fill
                    col_name = df.columns[col_num - 1]
                    if col_name.endswith("_TSDF_area") or col_name.endswith("_time"):
                        cell.alignment = align_right
                        cell.number_format = "0.00"
                    elif col_name in ["wound_code", "wound_folder"]:
                        cell.alignment = align_left
                    else:
                        cell.alignment = align_center

            worksheet.row_dimensions[1].height = 28
            for row_num in range(2, len(df) + 2):
                worksheet.row_dimensions[row_num].height = 20

            for col in worksheet.columns:
                max_len = 0
                for cell in col:
                    val_str = str(cell.value or "")
                    if len(val_str) > max_len:
                        max_len = len(val_str)
                col_letter = col[0].column_letter
                worksheet.column_dimensions[col_letter].width = max(max_len + 4, 12)

        print(
            f"Successfully aggregated and saved to styled Excel: {output_file.resolve()}"
        )
    except Exception as e:
        print(f"Warning: Excel styling failed due to: {e}. Saving plain Excel...")
        try:
            df.to_excel(output_file, index=False)
            print(f"Successfully saved to plain Excel: {output_file.resolve()}")
        except Exception as ex:
            csv_fallback = output_file.with_suffix(".csv")
            df.to_csv(csv_fallback, index=False)
            print(
                f"Excel save failed: {ex}. Saved results to CSV fallback: {csv_fallback.resolve()}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect Burns3D multi-view experiment results into a single file."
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
