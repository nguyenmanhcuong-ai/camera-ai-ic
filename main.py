# main.py

import cv2
import threading
import queue
from functools import partial
import numpy as np
import time
import argparse

# Import từ các module đã tách
from core.utils import load_config, save_config
from core.stream_manager import frame_producer
from core.ai_processor import ai_consumer
from core.constants import (
    APP_CONFIG_FILE, DISPLAY_WIDTH, DISPLAY_HEIGHT,
    FOCUSED_DISPLAY_WIDTH, FOCUSED_DISPLAY_HEIGHT
)

# --- BIẾN TOÀN CỤC CHO UI ---
config = None
active_camera_name = None
focused_camera_name = None
roi_drawing_points = {}
original_frame_dims = {}

# *** MỚI: Các biến trạng thái cho UI xóa trực quan ***
deletion_mode_camera = None # Tên camera đang ở chế độ xóa
highlighted_rule_index = -1 # Index của rule đang được tô sáng
mouse_pos = {} # Vị trí chuột cuối cùng trên mỗi cửa sổ

# --- CÁC HÀM XỬ LÝ UI ---
def mouse_callback(event, x, y, flags, param, camera_name):
    global roi_drawing_points, active_camera_name, focused_camera_name
    global deletion_mode_camera, highlighted_rule_index

    active_camera_name = camera_name
    mouse_pos[camera_name] = (x, y) # Cập nhật vị trí chuột liên tục

    # Phóng to/thu nhỏ
    if event == cv2.EVENT_LBUTTONDBLCLK:
        if focused_camera_name == camera_name:
            focused_camera_name = None
        else:
            focused_camera_name = camera_name
        return

    # Xử lý click chuột trong chế độ xóa
    if event == cv2.EVENT_LBUTTONDOWN:
        if deletion_mode_camera == camera_name and highlighted_rule_index != -1:
            # Xác nhận xóa rule đang được tô sáng
            print(f"INFO [{camera_name}]: Yêu cầu xóa rule index {highlighted_rule_index}")
            
            cam_config = None
            for branch in config['branches']:
                for cam in branch['cameras']:
                    if cam['cam_name'] == camera_name:
                        cam_config = cam
                        break
                if cam_config: break

            if cam_config and 0 <= highlighted_rule_index < len(cam_config['alert_rules']):
                rule_to_delete = cam_config['alert_rules'][highlighted_rule_index]
                rule_name = rule_to_delete.get('error_name') or f"Rule chua dat ten {highlighted_rule_index + 1}"
                
                # Xóa toàn bộ rule
                cam_config['alert_rules'].pop(highlighted_rule_index)
                
                if save_config(APP_CONFIG_FILE, config):
                    print(f"✅ INFO: Đã xóa hoàn toàn rule '{rule_name}'.")
                else:
                    print(f"❌ ERROR: Không thể lưu config sau khi xóa.")
                
                # Thoát khỏi chế độ xóa sau khi hoàn tất
                deletion_mode_camera = None
                highlighted_rule_index = -1
            return
        
        # Nếu không ở chế độ xóa, thực hiện vẽ ROI
        roi_drawing_points.setdefault(camera_name, []).append((x, y))
        print(f"INFO [{camera_name}]: Thêm điểm {len(roi_drawing_points[camera_name])} tại ({x}, {y})")

    elif event == cv2.EVENT_RBUTTONDOWN:
        if roi_drawing_points.get(camera_name):
            roi_drawing_points[camera_name].pop()
            print(f"INFO [{camera_name}]: Xóa điểm cuối cùng.")

# *** THAY ĐỔI: Cập nhật hàm vẽ để bỏ background và thêm hiệu ứng tô sáng ***
def draw_existing_rois(frame, cam_name, display_dims):
    global original_frame_dims, config, deletion_mode_camera, highlighted_rule_index
    
    orig_w, orig_h = original_frame_dims.get(cam_name, (0, 0))
    if orig_w == 0: return frame

    display_w, display_h = display_dims
    scale_x = display_w / orig_w
    scale_y = display_h / orig_h

    cam_config = None
    for branch in config.get('branches', []):
        for cam in branch.get('cameras', []):
            if cam['cam_name'] == cam_name:
                cam_config = cam
                break
        if cam_config: break

    is_in_deletion_mode = (deletion_mode_camera == cam_name)

    if cam_config:
        for i, rule in enumerate(cam_config.get('alert_rules', [])):
            roi_coords = rule.get('roi_coords')
            if roi_coords and len(roi_coords) >= 3:
                scaled_roi = np.array([[[int(p[0] * scale_x), int(p[1] * scale_y)]] for p in roi_coords], dtype=np.int32)
                
                color = (0, 255, 255) # Vàng
                thickness = 1

                if is_in_deletion_mode and i == highlighted_rule_index:
                    color = (0, 0, 255) # Đỏ
                    thickness = 2

                cv2.polylines(frame, [scaled_roi], isClosed=True, color=color, thickness=thickness)
                
    return frame

def draw_current_roi_in_progress(frame, cam_name):
    points = roi_drawing_points.get(cam_name, [])
    if len(points) > 0:
        for point in points:    
            cv2.circle(frame, point, 5, (0, 0, 255), -1)
        if len(points) > 1:
            cv2.polylines(frame, [np.array(points)], isClosed=False, color=(0, 255, 255), thickness=2)
    return frame

def select_branch(config_data):
    branches = config_data.get('branches', [])
    if not branches:
        print("⚠️ LỖI: Không tìm thấy chi nhánh nào trong file config.")
        return None

    print("\n" + "="*40)
    print(" VUI CHỌN CHI NHÁNH ĐỂ GIÁM SÁT ".center(40, ' '))
    print("="*40)
    for i, branch in enumerate(branches):
        branch_name = branch.get('branch_name', f'Chi nhánh không tên {i+1}')
        cam_count = len(branch.get('cameras', []))
        print(f"  [{i+1}] {branch_name} ({cam_count} camera)")
    print("="*40)

    while True:
        try:
            choice = input(f"➡️ Nhập lựa chọn của bạn (1-{len(branches)}): ")
            choice_index = int(choice) - 1
            if 0 <= choice_index < len(branches):
                return branches[choice_index]
        except (ValueError, IndexError):
            print("❌ Lỗi: Vui lòng nhập một số hợp lệ.")
        except (KeyboardInterrupt, EOFError):
            return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy ứng dụng giám sát camera AI.")
    parser.add_argument('--headless', action='store_true', help="Chạy ở chế độ không giao diện.")
    args = parser.parse_args()
    is_headless = args.headless

    if is_headless:
        print("✅ INFO: Chạy ở chế độ Headless.")

    config = load_config(APP_CONFIG_FILE)
    if not config: exit()
    
    selected_branch_config = select_branch(config)
    if not selected_branch_config: exit()

    all_cameras_config = selected_branch_config.get('cameras', [])
    if not all_cameras_config:
        print(f"⚠️ LỖI: Chi nhánh không có camera nào.")
        exit()

    roi_drawing_points = {cam['cam_name']: [] for cam in all_cameras_config}
    latest_frames = {cam['cam_name']: None for cam in all_cameras_config}
    
    frame_queue = queue.Queue(maxsize=len(all_cameras_config) * 2)
    display_queue = queue.Queue()
    running_event = threading.Event()
    running_event.set()
    threads = []
    
    print(f"INFO: Khởi tạo {len(all_cameras_config)} camera...")
    for cam_info in all_cameras_config:
        # 🚨 THAY ĐỔI: Thêm tham số is_headless vào args của frame_producer
        producer = threading.Thread(target=frame_producer, args=(cam_info['cam_name'], cam_info['url'], frame_queue, running_event, is_headless), daemon=True)
        threads.append(producer)
        producer.start()

    consumer = threading.Thread(target=ai_consumer, args=(config, frame_queue, display_queue, running_event, is_headless), daemon=True)
    threads.append(consumer)
    consumer.start()
    
    time.sleep(2)
    current_view_mode = None
    
    try:
        if not is_headless:
            while True:
                while not display_queue.empty():
                    try:
                        cam_name, annotated_frame = display_queue.get_nowait()
                        latest_frames[cam_name] = annotated_frame
                        if cam_name not in original_frame_dims:
                            h, w, _ = annotated_frame.shape
                            original_frame_dims[cam_name] = (w, h)
                    except queue.Empty:
                        break

                new_view_mode = 'focus' if focused_camera_name else 'grid'
                
                if new_view_mode != current_view_mode:
                    cv2.destroyAllWindows()
                    if new_view_mode == 'grid':
                        for cam_info in all_cameras_config:
                            win_name = f"CAM: {cam_info['cam_name']}"
                            cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
                            cv2.setMouseCallback(win_name, partial(mouse_callback, camera_name=cam_info['cam_name']))
                    elif new_view_mode == 'focus':
                        win_name = f"CAM: {focused_camera_name} [FOCUS]"
                        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
                        cv2.setMouseCallback(win_name, partial(mouse_callback, camera_name=focused_camera_name))
                    current_view_mode = new_view_mode

                # Xử lý logic tô sáng ROI trong chế độ xóa
                highlighted_rule_index = -1
                if deletion_mode_camera and deletion_mode_camera in mouse_pos:
                    cam_conf = next((c for b in config['branches'] for c in b['cameras'] if c['cam_name'] == deletion_mode_camera), None)
                    if cam_conf and deletion_mode_camera in original_frame_dims:
                        orig_w, orig_h = original_frame_dims[deletion_mode_camera]
                        disp_w, disp_h = (FOCUSED_DISPLAY_WIDTH, FOCUSED_DISPLAY_HEIGHT) if focused_camera_name == deletion_mode_camera else (DISPLAY_WIDTH, DISPLAY_HEIGHT)
                        scale_x, scale_y = disp_w / orig_w, disp_h / orig_h
                        
                        mx, my = mouse_pos[deletion_mode_camera]

                        for i, rule in enumerate(cam_conf.get('alert_rules', [])):
                            coords = rule.get('roi_coords')
                            if coords and len(coords) >= 3:
                                scaled_poly = np.array([[int(p[0] * scale_x), int(p[1] * scale_y)] for p in coords], dtype=np.int32)
                                if cv2.pointPolygonTest(scaled_poly, (mx, my), False) >= 0:
                                    highlighted_rule_index = i
                                    break
                # Vòng lặp hiển thị chính
                cams_to_show = all_cameras_config if current_view_mode == 'grid' else [next(c for c in all_cameras_config if c['cam_name'] == focused_camera_name)]
                for cam_info in cams_to_show:
                    cam_name = cam_info['cam_name']
                    is_focus = (cam_name == focused_camera_name)
                    win_name = f"CAM: {cam_name}" + (" [FOCUS]" if is_focus else "")
                    disp_dims = (FOCUSED_DISPLAY_WIDTH, FOCUSED_DISPLAY_HEIGHT) if is_focus else (DISPLAY_WIDTH, DISPLAY_HEIGHT)

                    display_frame = latest_frames.get(cam_name)
                    if display_frame is None:
                        display_frame = np.zeros((disp_dims[1], disp_dims[0], 3), dtype="uint8")
                        cv2.putText(display_frame, "Dang ket noi...", (20, disp_dims[1]//2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                    else:
                        display_frame = cv2.resize(display_frame, disp_dims)
                        display_frame = draw_existing_rois(display_frame, cam_name, disp_dims)
                        display_frame = draw_current_roi_in_progress(display_frame, cam_name)

                        if deletion_mode_camera == cam_name:
                            cv2.putText(display_frame, "CHE DO XOA: Di chuot va CLICK de xoa ROI. Nhan ESC de thoat.",
                                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                    cv2.imshow(win_name, display_frame)

                key = cv2.waitKey(50) & 0xFF
                if key == ord('q'): break
                elif key == 27: # Phím ESC
                    if deletion_mode_camera:
                        print("INFO: Đã thoát chế độ xóa.")
                        deletion_mode_camera = None
                
                elif key == ord('c'): # Lưu ROI
                    if active_camera_name and roi_drawing_points.get(active_camera_name) and len(roi_drawing_points[active_camera_name]) >= 3:
                        points_to_save = roi_drawing_points[active_camera_name]
                        frame_w, frame_h = original_frame_dims.get(active_camera_name, (0, 0))
                        cam_config = next((c for b in config['branches'] for c in b['cameras'] if c['cam_name'] == active_camera_name), None)
                        if frame_w > 0 and cam_config:
                            disp_w, disp_h = (FOCUSED_DISPLAY_WIDTH, FOCUSED_DISPLAY_HEIGHT) if focused_camera_name == active_camera_name else (DISPLAY_WIDTH, DISPLAY_HEIGHT)
                            scale_x, scale_y = frame_w / disp_w, frame_h / disp_h
                            scaled_points = [[int(p[0] * scale_x), int(p[1] * scale_y)] for p in points_to_save]
                            new_rule = {"error_name": None, "rule_type": None, "threshold_seconds": None, "roi_coords": scaled_points}
                            cam_config.setdefault('alert_rules', []).append(new_rule)
                            if save_config(APP_CONFIG_FILE, config):
                                print(f"✅ INFO: Đã thêm ROI mới cho '{active_camera_name}'. Vui lòng sửa file config.")
                                roi_drawing_points[active_camera_name] = []
                
                elif key == ord('r'):
                    if active_camera_name and roi_drawing_points.get(active_camera_name):
                        roi_drawing_points[active_camera_name] = []
                        print(f"INFO [{active_camera_name}]: Đã hủy ROI đang vẽ.")

                elif key == ord('x'):
                    if deletion_mode_camera:
                        deletion_mode_camera = None
                        print("INFO: Đã thoát chế độ xóa.")
                    elif active_camera_name:
                        deletion_mode_camera = active_camera_name
                        print(f"INFO: Đã bật chế độ xóa cho camera '{active_camera_name}'. Di chuột và click để xóa ROI.")

        else:
            print("INFO: Chạy nền. Nhấn Ctrl+C để thoát.")
            while True: time.sleep(1)

    except KeyboardInterrupt:
        print("\nINFO: Nhận tín hiệu thoát...")
    finally:
        print("INFO: Đang dừng các luồng...")
        running_event.clear()
        for t in threads: t.join(timeout=2)
        if not is_headless: cv2.destroyAllWindows()
        print("✅ Chương trình đã kết thúc.")

        #GUI Mode (Chỉnh ROI): python main.py
        #Headless Mode (Realtime): python main.py --headless