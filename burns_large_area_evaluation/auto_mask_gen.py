import os
import glob
import cv2
import numpy as np
import json
from tqdm import tqdm

# 嘗試匯入 rembg
try:
    from rembg import remove, new_session

    REMBG_AVAILABLE = True
except ImportError:
    REMBG_AVAILABLE = False
    print("警告: 未安裝 rembg 模組。若要使用 'color' 模式，請執行: pip install rembg")


def generate_mask_from_depth(
    depth_file, output_mask_path, min_dist=0.07, max_dist=0.30
):
    """
    [Depth 模式] 根據深度距離自動產生 Mask
    """
    try:
        # 讀取 metaData 取得解析度
        meta_path = depth_file.replace("depth.raw", "metaData.json")
        width, height = 1280, 720  # 預設值

        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
                width = meta["FrameInfo"]["ResolutionX"]
                height = meta["FrameInfo"]["ResolutionY"]

        if not os.path.exists(depth_file):
            return False

        # 讀取 Raw data
        depth_data = np.fromfile(depth_file, dtype=np.uint16).reshape((height, width))
        depth_in_meters = depth_data / 10000.0

        # 1. 產生初始 Mask
        mask = np.zeros_like(depth_in_meters, dtype=np.uint8)
        mask[(depth_in_meters >= min_dist) & (depth_in_meters <= max_dist)] = 255

        # 2. 修補邏輯
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # 3. 只保留最大區塊
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask = np.zeros_like(mask)
            mask[labels == largest_label] = 255

        cv2.imwrite(output_mask_path, mask)
        return True
    except Exception as e:
        print(f"Failed to process depth {depth_file}: {e}")
        return False


def generate_mask_from_color(color_file, output_mask_path, session=None):
    """
    [Color AI 模式] 使用 rembg 產生 Mask
    關鍵修改：使用 session 來指定模型
    """
    if not REMBG_AVAILABLE:
        print("Error: rembg not installed.")
        return False

    try:
        if not os.path.exists(color_file):
            return False

        image = cv2.imread(color_file)
        if image is None:
            return False

        # --- 核心修改區域 ---
        # 使用傳入的 session (包含了模型資訊) 進行去背
        # 如果沒有傳入 session，rembg 會用預設的 u2net (一般物體)，這容易只抓到手錶
        # 我們在 main 函式中會建立一個 u2net_human_seg (人體專用) 的 session

        # 參數調整：
        # alpha_matting=True: 會讓邊緣半透明處理得更好 (例如手毛)，但速度較慢
        # alpha_matting_foreground_threshold: 控制前景判斷的嚴格程度 (預設240)
        # 如果覺得手不夠完整，可以稍微調低 threshold，例如 200
        output = remove(
            image,
            session=session,
            alpha_matting=True,  # 如果覺得邊緣太虛，可以設為 False，比較快且邊緣銳利
            # alpha_matting_foreground_threshold=200
        )
        # ------------------

        # 提取 Alpha 通道
        mask_alpha = output[:, :, 3]

        # 二值化
        _, mask_binary = cv2.threshold(mask_alpha, 127, 255, cv2.THRESH_BINARY)

        # --- 額外處理: 確保內部沒有小破洞 ---
        # 有時候手錶表面反光會被誤判成背景挖空，這裡用閉運算補起來
        kernel = np.ones((5, 5), np.uint8)
        mask_binary = cv2.morphologyEx(
            mask_binary, cv2.MORPH_CLOSE, kernel, iterations=2
        )

        cv2.imwrite(output_mask_path, mask_binary)
        return True
    except Exception as e:
        print(f"Failed to process color {color_file}: {e}")
        return False


def batch_process_folders(
    root_folder, min_dist, max_dist, mode="depth", session="u2net"
):
    print(f"Starting batch process in [{mode}] mode...")

    target_filename = "depth.raw" if mode == "depth" else "color.png"
    files = glob.glob(os.path.join(root_folder, "**", target_filename), recursive=True)

    print(f"Found {len(files)} target files. Generating masks...")

    # --- 初始化 AI 模型 Session ---
    rembg_session = None
    if mode == "color" and REMBG_AVAILABLE:
        print(f"Loading AI Model: {session} (這可能需要一點時間下載)...")
        # 這裡指定模型名稱：u2net_human_seg 專門用於人體分割
        # 第一次執行會自動下載模型
        rembg_session = new_session(session)

    success_count = 0

    for file_path in tqdm(files):
        folder = os.path.dirname(file_path)
        mask_path = os.path.join(folder, "Depth_Mask.png")

        if mode == "depth":
            if generate_mask_from_depth(
                file_path, mask_path, min_dist=min_dist, max_dist=max_dist
            ):
                success_count += 1
        elif mode == "color":
            # 將載入好的 session 傳進去，避免每張圖都重新載入模型 (會很慢)
            if generate_mask_from_color(file_path, mask_path, session=rembg_session):
                success_count += 1

    print(f"Processing complete. Successfully generated {success_count} masks.")


if __name__ == "__main__":
    dataset_root = r"./data/yu_hsien/"

    # 切換模式: "depth" 或 "color"
    current_mode = "color"

    # Select session used for model inference
    session = "u2net"

    min_dist = 0.02
    max_dist = 0.175

    batch_process_folders(
        dataset_root, min_dist, max_dist, mode=current_mode, session=session
    )
