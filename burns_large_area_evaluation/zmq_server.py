import zmq
import msgpack
import numpy as np
import cv2
import open3d as o3d
import time

# 引用您原本專案中的模組
from src import tsdf_fusion

def main():
    # ---------------------------------------------------------
    # 1. 初始化 ZeroMQ (REP 模式)
    # ---------------------------------------------------------
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind("tcp://*:5555")
    print("[Python] Server listening on tcp://*:5555")
    print("[Python] Waiting for RealSense data from C#...")

    # ---------------------------------------------------------
    # 2. 初始化 TSDF Fusion (使用您的模組)
    # ---------------------------------------------------------
    # 根據您的 config 設定，這裡啟用 GPU 加速
    # voxel_size 可以根據需求調整 (例如 0.005 = 5mm)
    tsdf_volume = tsdf_fusion.TSDFFusion(voxel_size=0.005, use_gpu=True)
    
    # 假設相機不動 (如果需要相機追蹤，這裡需要加入 registration 模組的邏輯)
    # 目前先設為單位矩陣
    current_pose = np.eye(4)

    # ---------------------------------------------------------
    # 3. 初始化 Open3D 視覺化視窗
    # ---------------------------------------------------------
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Real-time 3D Reconstruction", width=1280, height=720)
    
    # 加入一個空的 Mesh 避免報錯
    mesh = o3d.geometry.TriangleMesh()
    vis.add_geometry(mesh)

    # 調整初始視角 (可選)
    view_ctl = vis.get_view_control()
    view_ctl.set_zoom(0.8)

    frame_count = 0

    try:
        while True:
            # --- A. 接收 C# 傳來的 MsgPack 數據 ---
            # 這是阻塞操作，會等待 C# 發送
            message = socket.recv()
            
            # --- B. 解包 MsgPack ---
            # C# 的 MessagePackSerializer 預設會將 Key(0)...Key(7) 序列化為一個 Array (List)
            # data 內容順序: [Width, Height, Fx, Fy, PPx, PPy, DepthBytes, ColorBytes]
            try:
                data = msgpack.unpackb(message, raw=False) # raw=False 讓字串解碼為 str (雖然這裡沒字串)
            except Exception as e:
                print(f"Unpack error: {e}")
                socket.send(b"ERR")
                continue

            # 根據 Key(0) ~ Key(7) 的順序讀取
            width = data[0]
            height = data[1]
            fx = data[2]
            fy = data[3]
            cx = data[4]
            cy = data[5]
            depth_bytes = data[6]
            color_bytes = data[7]

            # --- C. 還原圖片數據 ---
            
            # 1. 深度圖: byte[] -> uint16 -> float32 (meters)
            # C# 傳來的是 ushort (16-bit) 的 byte array
            depth_raw = np.frombuffer(depth_bytes, dtype=np.uint16).reshape((height, width))
            # 假設 RealSense 深度單位是 10000 (1m = 10000 units)，這與您的 data_loader 一致
            depth_img = depth_raw.astype(np.float32) / 10000.0 

            # 2. 彩色圖: JPEG bytes -> RGB Image
            # C# 使用 .Save(ms, ImageFormat.Jpeg)
            # 使用 cv2.imdecode 直接解碼記憶體中的 JPEG
            color_np = cv2.imdecode(np.frombuffer(color_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            # OpenCV 預設是 BGR，轉為 RGB 給 Open3D
            color_rgb = cv2.cvtColor(color_np, cv2.COLOR_BGR2RGB)

            # --- D. 建立 Open3D 物件 ---
            o3d_depth = o3d.geometry.Image(depth_img)
            o3d_color = o3d.geometry.Image(color_rgb)
            intrinsic = o3d.camera.PinholeCameraIntrinsic(width, height, fx, fy, cx, cy)

            # --- E. TSDF 融合 ---
            # 將當前幀整合進體積
            tsdf_volume.integrate(o3d_depth, o3d_color, intrinsic, current_pose)

            # --- F. 更新視覺化 (每幾幀更新一次 Mesh 以提升效能) ---
            # 如果 GPU 強大，可以設為 1 (每幀更新)
            if frame_count % 1 == 0:
                # 從 TSDF 提取 Mesh
                new_mesh = tsdf_volume.extract_mesh()
                
                # 更新視窗中的幾何
                # 注意：為了效能，通常直接 clear 再 add 是最簡單的方法
                # 如果是 Legacy Mesh (CPU)，可以用 vis.update_geometry，但通常需要頂點數不變
                # 所以對於動態生長的 Mesh，remove -> add 是標準做法
                vis.clear_geometries()
                vis.add_geometry(new_mesh)
                
                # 保持視角不被重置 (這很重要！)
                # 注意：clear_geometries 可能會重置視角，如果不希望重置，可以使用 remove_geometry
                # vis.remove_geometry(mesh, reset_bounding_box=False)
                # mesh = new_mesh
                # vis.add_geometry(mesh, reset_bounding_box=False)

            # 處理視窗事件 (滑鼠旋轉、縮放)
            vis.poll_events()
            vis.update_renderer()

            # --- G. 回覆 C# ---
            # 發送簡單的 ACK，讓 C# 知道可以發送下一幀了
            socket.send(b"ACK")
            
            frame_count += 1
            # print(f"Processed frame {frame_count}")

    except KeyboardInterrupt:
        print("Interrupted by user")
    except Exception as e:
        print(f"Server Error: {e}")
    finally:
        vis.destroy_window()
        socket.close()
        context.term()
        print("Server closed")

if __name__ == "__main__":
    main()
