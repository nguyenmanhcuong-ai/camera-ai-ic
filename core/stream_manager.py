
# core/stream_manager.py

import os
# [CẤU HÌNH MẠNH TAY] Thiết lập biến môi trường NGAY ĐẦU TIÊN
# Bắt buộc OpenCV dùng TCP và giảm timeout để tránh treo
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"

import cv2
import time
import queue
import subprocess
import numpy as np

# --- CẤU HÌNH ĐỘ PHÂN GIẢI ---
FFMPEG_OUTPUT_WIDTH = 1280
FFMPEG_OUTPUT_HEIGHT = 720 
PIXEL_SIZE = 3 # BGR

def frame_producer(cam_name, rtsp_url, frame_q, running_event, is_headless):
    """
    PRODUCER: Luồng đọc camera.
    """
    
    # =========================================================================
    # CHẾ ĐỘ 1: GUI (Dùng OpenCV)
    # =========================================================================
    if not is_headless:
        print(f"INFO: [GUI MODE] Đang kết nối '{cam_name}' bằng OpenCV (TCP Forced)...")
        
        # [THAY ĐỔI] Thêm tham số cv2.CAP_FFMPEG để chắc chắn dùng backend này
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 
        
        while running_event.is_set():
            if not cap.isOpened():
                print(f"WARN: [{cam_name}] Mất kết nối. Thử lại sau 5s...")
                time.sleep(5)
                cap.release()
                # Re-init với CAP_FFMPEG
                cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
                continue
            
            ret, frame = cap.read()
            if ret:
                if frame_q.full():
                    try: frame_q.get_nowait()
                    except queue.Empty: pass
                
                try: frame_q.put_nowait((cam_name, frame))
                except queue.Full: pass
            else:
                # [FIX] Log nhẹ nhàng hơn, không spam
                # print(f"WARN: [{cam_name}] Frame drop/Reconnecting...")
                cap.release()
                time.sleep(1) # Nghỉ ngắn hơn chút
                cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        cap.release()

    # =========================================================================
    # CHẾ ĐỘ 2: HEADLESS (Dùng FFmpeg Subprocess)
    # =========================================================================
    else: 
        print(f"INFO: [HEADLESS MODE] Đang kết nối '{cam_name}' bằng FFmpeg...")
        
        ffmpeg_cmd = [
            'ffmpeg',
            '-loglevel', 'fatal',    # [THAY ĐỔI] Chỉ hiện lỗi "chết người" (fatal), ẩn lỗi hevc
            '-hide_banner',
            
            '-rtsp_transport', 'tcp',   
            '-rtsp_flags', 'prefer_tcp', # [MỚI] Thêm cờ ưu tiên TCP
            
            # [QUAN TRỌNG] Bỏ qua lỗi check hevc để không spam log "Could not find ref"
            '-err_detect', 'ignore_err', 
            
            '-flags', 'low_delay',      
            '-strict', 'experimental',
            '-i', rtsp_url,            
            
            '-vf', f'scale={FFMPEG_OUTPUT_WIDTH}:{FFMPEG_OUTPUT_HEIGHT},format=bgr24',
            
            '-vcodec', 'rawvideo',      
            '-an', '-sn',               
            '-f', 'image2pipe',         
            '-'                         
        ]
        
        process = None
        raw_frame_size = FFMPEG_OUTPUT_WIDTH * FFMPEG_OUTPUT_HEIGHT * PIXEL_SIZE
        
        while running_event.is_set():
            if process is None or process.poll() is not None:
                if process is not None: process.kill() 
                try:
                    process = subprocess.Popen(
                        ffmpeg_cmd, 
                        stdout=subprocess.PIPE, 
                        # [QUAN TRỌNG] Chuyển stderr về DEVNULL nếu muốn im lặng tuyệt đối
                        # stderr=subprocess.DEVNULL, 
                        stderr=None, # Để None nếu vẫn muốn xem lỗi fatal
                        bufsize=10**7 
                    )
                    print(f"✅ INFO: [{cam_name}] FFmpeg started.")
                except FileNotFoundError:
                    print("❌ LỖI: Không tìm thấy ffmpeg.")
                    return 
            
            try:
                raw_frame_data = process.stdout.read(raw_frame_size)
                
                if not raw_frame_data:
                    # print(f"WARN: [{cam_name}] No data. Reconnecting...")
                    process.kill()
                    process = None
                    time.sleep(1) 
                    continue
                    
                if len(raw_frame_data) != raw_frame_size:
                    continue

                frame = np.frombuffer(raw_frame_data, dtype=np.uint8).reshape((FFMPEG_OUTPUT_HEIGHT, FFMPEG_OUTPUT_WIDTH, PIXEL_SIZE))
                
                if frame_q.full():
                    try: frame_q.get_nowait()
                    except queue.Empty: pass
                
                frame_q.put_nowait((cam_name, frame))
                
            except Exception:
                if process: process.kill()
                process = None
                time.sleep(1)

        if process: process.kill()
            
    print(f"INFO: Stopped producer '{cam_name}'.")
