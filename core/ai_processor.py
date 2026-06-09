# core/ai_processor.py

from ultralytics import YOLO
import cv2
import time
import numpy as np
import queue
import threading
# --- THAY ĐỔI Ở ĐÂY: Thêm log_error_to_supabase vào import ---
from .utils import log_error_to_supabase
from .constants import (
    MODEL_PATH, MOTION_DETECTION_THRESHOLD, AI_COOLDOWN_SECONDS,
    CONFIDENCE_THRESHOLD, CONFIDENCE_THRESHOLD_ITEMS,
    CLASS_CUSTOMER, CLASS_STAFF, CLASS_ICE_BUCKET, CLASS_MENU, CLASS_MICRO,
    RULE_ALERT_DEFAULTS,
)

NO_STAFF_RULE_TYPES = frozenset({"NO_STAFF_WITH_CUSTOMER", "NO_STAFF_WITH_CUSTOMER_ELEVATOR"})


def _rule_chain_key(rule_type, rule_index):
    """Key duy nhất mỗi ROI (nhiều ROI cùng rule_type trên một camera)."""
    return f"{rule_type or 'UNKNOWN'}_{rule_index}"


def _resolve_rule_alert(rule, rule_index):
    """
    Lấy error_name / threshold_seconds từ RULE_ALERT_DEFAULTS (hoặc JSON ghi đè).
    COUNTER_MONITOR: luôn dùng message + giây do check_counter_monitor trả về khi báo lỗi.
    """
    rtype = rule.get("rule_type") or "UNKNOWN"
    defaults = RULE_ALERT_DEFAULTS.get(rtype, {})
    chain_key = _rule_chain_key(rtype, rule_index)

    raw_name = rule.get("error_name")
    if raw_name is not None and str(raw_name).strip().lower() in ("", "null", "none"):
        raw_name = None
    error_name = raw_name if raw_name else defaults.get("error_name") or chain_key

    if "threshold_seconds" in rule and rule["threshold_seconds"] is not None:
        threshold_seconds = rule["threshold_seconds"]
    else:
        threshold_seconds = defaults.get("threshold_seconds", 60)

    return chain_key, error_name, threshold_seconds

# ------------------- RULE ENGINE (Bộ xử lý luật) -------------------

def check_no_staff_with_customer(detected_objects, params):
    """
    Hàm 1: Có khách nhưng không có nhân viên.
    """
    customer_count = detected_objects.get(CLASS_CUSTOMER, 0)
    staff_count = detected_objects.get(CLASS_STAFF, 0)
    
    if customer_count > 0 and staff_count == 0:
        return True, None, None
        
    return False, None, None

def check_customer_needs_assistance(detected_objects, params):
    """
    Hàm 2: Có khách + Có đồ vật (xô đá/menu/micro) + KHÔNG có nhân viên.
    """
    customer_count = detected_objects.get(CLASS_CUSTOMER, 0)
    staff_count = detected_objects.get(CLASS_STAFF, 0)
    
    ice_bucket_count = detected_objects.get(CLASS_ICE_BUCKET, 0)
    menu_count = detected_objects.get(CLASS_MENU, 0)
    micro_count = detected_objects.get(CLASS_MICRO, 0)
    
    is_customer_present = customer_count > 0
    is_staff_absent = staff_count == 0
    is_item_present = (ice_bucket_count > 0 or menu_count > 0 or micro_count > 0)
    
    if is_customer_present and is_staff_absent and is_item_present:
        return True, None, None
        
    return False, None, None

def check_counter_monitor(detected_objects, params):
    """
    Hàm 3: Logic cho Quầy Counter:
    1. Không có NV + Không có Khách (Quầy trống) -> Báo sau 15 phút.
    2. Không có NV + Có Khách (Khách đợi) -> Báo sau 10 giây.
    """
    customer_count = detected_objects.get(CLASS_CUSTOMER, 0)
    staff_count = detected_objects.get(CLASS_STAFF, 0)

    # 1. Có nhân viên -> Không lỗi
    if staff_count > 0:
        return False, None, None

    # 2. KHÔNG có nhân viên
    if customer_count > 0:
        return True, 10, "Không có nhân viên trực quầy phục vụ khách"
    else:
        return True, 600, "Không có nhân viên trực quầy (quầy bỏ trống)"

RULE_HANDLERS = {
    "NO_STAFF_WITH_CUSTOMER": check_no_staff_with_customer,
    "NO_STAFF_WITH_CUSTOMER_ELEVATOR": check_no_staff_with_customer,
    "CUSTOMER_NEEDS_ASSISTANCE": check_customer_needs_assistance,
    "COUNTER_MONITOR": check_counter_monitor,
}
# ------------------------------------------------------------------

def ai_consumer(config, frame_q, display_q, running_event, is_headless):
    print("INFO: Bắt đầu luồng consumer (AI processing)...")
    
    # Tải model
    model = YOLO(MODEL_PATH)

    # --- Khởi tạo các map và trạng thái ---
    branch_map, camera_map = {}, {}
    for branch in config.get('branches', []):
        for cam in branch.get('cameras', []):
            branch_map[cam['cam_name']] = branch
            camera_map[cam['cam_name']] = cam

    # Các biến lưu trạng thái cảnh báo
    last_alert_trigger_time = {} 
    alert_sent_flags = {}
    last_alert_sub_type = {} # Lưu loại lỗi phụ

    # Các biến cho tính năng "Smart Cooldown"
    last_staff_interaction_time = {}
    customer_count_at_interaction = {}

    # Khởi tạo giá trị mặc định
    for cam_name, cam_data in camera_map.items():
        rules = cam_data.get('alert_rules', [])
        last_alert_trigger_time[cam_name] = {}
        alert_sent_flags[cam_name] = {}
        last_alert_sub_type[cam_name] = {}
        last_staff_interaction_time[cam_name] = {}
        customer_count_at_interaction[cam_name] = {}
        for i, rule in enumerate(rules):
            rk, _, _ = _resolve_rule_alert(rule, i)
            last_alert_trigger_time[cam_name][rk] = 0
            alert_sent_flags[cam_name][rk] = False
            last_alert_sub_type[cam_name][rk] = None
            last_staff_interaction_time[cam_name][rk] = 0
            customer_count_at_interaction[cam_name][rk] = 0

    background_subtractors = {name: cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=False) for name in camera_map}
    ai_active_flags = {name: False for name in camera_map}
    last_person_detected_time = {name: 0 for name in camera_map}

    STAFF_LEAVING_GRACE_PERIOD = 60 

    while running_event.is_set():
        try:
            cam_name, current_frame = frame_q.get(timeout=1)
        except queue.Empty:
            continue
        
        cam_info = camera_map.get(cam_name, {})
        branch_info = branch_map.get(cam_name, {})
        if not cam_info or not branch_info: continue

        annotated_frame = current_frame.copy()
        alert_rules = cam_info.get('alert_rules', [])
        
        # Lấy tất cả các ROI hợp lệ
        valid_rois_np = [np.array(rule['roi_coords'], dtype=np.int32) 
                         for rule in alert_rules 
                         if rule.get('roi_coords') and len(rule['roi_coords']) >= 3]

        if not valid_rois_np:
            cv2.putText(annotated_frame, "VUI LONG VE ROI (nhan 'c' de luu)", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            display_q.put((cam_name, annotated_frame))
            continue
        
        # --- BƯỚC 1: PHÁT HIỆN CHUYỂN ĐỘNG ---
        is_ai_on = ai_active_flags.get(cam_name, False)
        if not is_ai_on:
            combined_mask = np.zeros(current_frame.shape[:2], dtype=np.uint8)
            for roi_np in valid_rois_np:
                cv2.fillPoly(combined_mask, [roi_np], 255)
            
            roi_frame = cv2.bitwise_and(current_frame, current_frame, mask=combined_mask)
            if roi_frame.size > 0:
                fg_mask = background_subtractors[cam_name].apply(cv2.GaussianBlur(roi_frame, (5, 5), 0))
                _, fg_mask = cv2.threshold(fg_mask, 250, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(cv2.erode(cv2.dilate(fg_mask, None, iterations=2), None, iterations=2), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if any(cv2.contourArea(c) > MOTION_DETECTION_THRESHOLD for c in contours):
                    ai_active_flags[cam_name] = True
                    last_person_detected_time[cam_name] = time.time()
        
        # --- BƯỚC 2: XỬ LÝ AI ---
        if ai_active_flags.get(cam_name):
            cv2.putText(annotated_frame, "AI: ON", (annotated_frame.shape[1] - 100, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            results = model(current_frame, verbose=False, device='cuda') # Chuyển sang 'cpu' nếu ko có card rời
            
            all_detected_boxes = []
            total_people_count = 0
            
            boxes_to_iterate = results[0].obb
            if boxes_to_iterate is None: boxes_to_iterate = results[0].boxes
            
            if boxes_to_iterate is not None:
                for box in boxes_to_iterate:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    if class_id not in model.names: continue 

                    required_confidence = CONFIDENCE_THRESHOLD
                    if class_id in [2, 3, 4]: required_confidence = CONFIDENCE_THRESHOLD_ITEMS
                    
                    if confidence < required_confidence: continue

                    raw_name = model.names[class_id]
                    class_name = raw_name.lower().strip()

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    all_detected_boxes.append({'box': (x1, y1, x2, y2), 'class_name': class_name, 'confidence': confidence})

                    color = (0, 255, 0) if class_name == CLASS_STAFF else ((255, 165, 0) if class_name == CLASS_CUSTOMER else (255,0,255))
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    label = f"{class_name} {confidence:.2f}"
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                    cv2.rectangle(annotated_frame, (x1, y1 - h - 5), (x1 + w, y1), color, -1)
                    cv2.putText(annotated_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            # === THÊM ĐOẠN NÀY ĐỂ DEBUG TRÊN CONSOLE ===
            # In ra màn hình mỗi khi phát hiện người để biết AI đang chạy
            if total_people_count > 0:
                print(f"👀 AI [{cam_name}]: Thấy {total_people_count} người (Khách: {objects_in_this_roi_counts.get(CLASS_CUSTOMER, 0)} - NV: {objects_in_this_roi_counts.get(CLASS_STAFF, 0)})")
            # ===========================================            
            
            
            # --- BƯỚC 3: KIỂM TRA CÁC LUẬT (RULE ENGINE) ---
            overall_status_text = "Status: OK"
            status_color = (0, 255, 0)
            
            for i, rule in enumerate(alert_rules):
                roi_coords = rule.get('roi_coords')
                if not roi_coords or len(roi_coords) < 3: continue
                
                roi_np = np.array(roi_coords, dtype=np.int32)
                chain_key, resolved_error_name, resolved_threshold = _resolve_rule_alert(rule, i)

                objects_in_this_roi_counts = {}
                for detected_obj in all_detected_boxes:
                    x1, y1, x2, y2 = detected_obj['box']
                    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
                    if cv2.pointPolygonTest(roi_np, (float(center_x), float(center_y)), False) >= 0:
                        c_name = detected_obj['class_name']
                        objects_in_this_roi_counts[c_name] = objects_in_this_roi_counts.get(c_name, 0) + 1
                
                customer_count_in_roi = objects_in_this_roi_counts.get(CLASS_CUSTOMER, 0)
                staff_count_in_roi = objects_in_this_roi_counts.get(CLASS_STAFF, 0)
                
                if customer_count_in_roi > 0 and staff_count_in_roi > 0:
                    last_staff_interaction_time[cam_name][chain_key] = time.time()
                    customer_count_at_interaction[cam_name][chain_key] = customer_count_in_roi

                total_people_count += sum(objects_in_this_roi_counts.values())

                # === GỌI HÀM XỬ LÝ LỖI ===
                handler = RULE_HANDLERS.get(rule.get('rule_type'))
                if not handler: continue

                params = rule.get('parameters', {})
                is_alert_condition, dynamic_threshold, alert_detail_msg = handler(objects_in_this_roi_counts, params)
                
                # Logic Smart Cooldown
                time_since_last_interaction = time.time() - last_staff_interaction_time[cam_name][chain_key]
                if rule.get('rule_type') in NO_STAFF_RULE_TYPES and time_since_last_interaction < STAFF_LEAVING_GRACE_PERIOD:
                    last_customer_count = customer_count_at_interaction[cam_name][chain_key]
                    if customer_count_in_roi <= last_customer_count:
                        is_alert_condition = False
                        time_left = int(STAFF_LEAVING_GRACE_PERIOD - time_since_last_interaction)
                        overall_status_text = f"Dang phuc vu... ({time_left}s)"
                        status_color = (128, 128, 128)
                
                # === XỬ LÝ GỬI CẢNH BÁO ===
                if is_alert_condition:
                    current_sub_type = alert_detail_msg
                    prev_sub_type = last_alert_sub_type[cam_name][chain_key]

                    if prev_sub_type != current_sub_type:
                        last_alert_trigger_time[cam_name][chain_key] = time.time()
                        last_alert_sub_type[cam_name][chain_key] = current_sub_type
                        alert_sent_flags[cam_name][chain_key] = False 
                    
                    elif last_alert_trigger_time[cam_name][chain_key] == 0:
                        last_alert_trigger_time[cam_name][chain_key] = time.time()
                        last_alert_sub_type[cam_name][chain_key] = current_sub_type

                else:
                    last_alert_trigger_time[cam_name][chain_key] = 0
                    last_alert_sub_type[cam_name][chain_key] = None
                    alert_sent_flags[cam_name][chain_key] = False
                
                if is_alert_condition and last_alert_trigger_time[cam_name][chain_key] > 0:
                    time_in_alert_state = time.time() - last_alert_trigger_time[cam_name][chain_key]
                    
                    threshold = dynamic_threshold if dynamic_threshold is not None else resolved_threshold
                    
                    if time_in_alert_state >= threshold and not alert_sent_flags[cam_name][chain_key]:
                        if alert_detail_msg:
                            warning_title = alert_detail_msg.upper()
                        else:
                            warning_title = (resolved_error_name if resolved_error_name else "LOI_CHUA_DAT_TEN").upper()

                        content_details = f"Phát hiện {objects_in_this_roi_counts.get(CLASS_CUSTOMER, 0)} khách, {objects_in_this_roi_counts.get(CLASS_STAFF, 0)} nhân viên."

                        # Gửi log lên Supabase + Google Drive (luồng riêng)
                        current_branch_id = branch_info.get('branch_id', 'unknown')
                        current_branch_name = branch_info.get('branch_name', 'Unknown Branch') # <-- MỚI: Lấy tên chi nhánh
                        
                        error_code_log = rule.get('rule_type', 'UNKNOWN')
                        
                        threading.Thread(
                            target=log_error_to_supabase, 
                            args=(
                                current_branch_id,      # 1. ID chi nhánh
                                current_branch_name,    # 2. Tên chi nhánh (MỚI)
                                cam_name,               # 3. Tên cam
                                error_code_log,         # 4. Mã lỗi
                                warning_title + ". " + content_details, # 5. Nội dung
                                annotated_frame         # 6. Ảnh
                            )
                        ).start()
                        # -------------------------------------------------------------------------

                        alert_sent_flags[cam_name][chain_key] = True
                    
                    if alert_sent_flags[cam_name][chain_key]:
                        overall_status_text = "DA GUI CANH BAO"
                        status_color = (0, 0, 255)
                    else:
                        overall_status_text = f"CANH BAO SAP XAY RA: {int(threshold - time_in_alert_state)}s"
                        status_color = (0, 165, 255)
                    break

            cv2.putText(annotated_frame, overall_status_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

            if total_people_count > 0:
                last_person_detected_time[cam_name] = time.time()
            if time.time() - last_person_detected_time.get(cam_name, 0) > AI_COOLDOWN_SECONDS:
                ai_active_flags[cam_name] = False
        
        # Chỉ đẩy vào hàng đợi hiển thị nếu KHÔNG PHẢI là headless
        if not is_headless:
            try:
                # Nếu queue đầy, vứt frame cũ đi để tránh lag GUI
                if display_q.full():
                    display_q.get_nowait()
                display_q.put_nowait((cam_name, annotated_frame))
            except queue.Full:
                pass
        
        # Nếu là Headless, frame này sẽ tự động được Python giải phóng khỏi RAM 
        # vì không còn biến nào tham chiếu đến nó nữa.

    print("INFO: Đã dừng luồng consumer.")