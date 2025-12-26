# core/utils.py

import os
import json
import requests
import cv2
import time
import io
import datetime
import threading

# --- THAY ĐỔI: Thư viện Google OAuth (Cho User Account) ---
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseUpload

# Thư viện Supabase
from supabase import create_client, Client

from .constants import (
    SUPABASE_URL, SUPABASE_KEY, 
    GOOGLE_DRIVE_FOLDER_ID # Lưu ý: Không cần GOOGLE_SERVICE_ACCOUNT_FILE nữa
)

# --- KHỞI TẠO CLIENT ---
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
SCOPES = ['https://www.googleapis.com/auth/drive']

def get_drive_service():
    """
    Tạo kết nối Google Drive bằng OAuth Token (User Account).
    Khắc phục lỗi Quota của Service Account.
    """
    creds = None
    
    # 1. Kiểm tra file token.json (Được tạo từ get_token.py)
    if os.path.exists('token.json'):
        try:
            creds = Credentials.from_authorized_user_file('token.json', SCOPES)
        except Exception:
            print("⚠️ File token.json bị lỗi. Hãy xóa đi và chạy lại get_token.py")
            return None
    
    # 2. Nếu chưa có hoặc token hết hạn, thử refresh hoặc báo lỗi
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception:
                print("⚠️ Token hết hạn và không thể refresh. Vui lòng chạy lại get_token.py")
                return None
        else:
            print("❌ LỖI: Chưa có file 'token.json'.")
            print("👉 Vui lòng chạy file 'get_token.py' một lần để đăng nhập Google trước.")
            return None
            
    return build('drive', 'v3', credentials=creds)

# --- CÁC HÀM CŨ (Load/Save Config, Telegram) GIỮ NGUYÊN ---
def load_config(filepath):
    if not os.path.exists(filepath): return None
    try:
        with open(filepath, 'r', encoding='utf-8') as f: return json.load(f)
    except: return None

def save_config(filepath, data):
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return True
    except: return False

def send_to_telegram(bot_token, chat_id, message, image_data):
    url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
    try:
        is_success, buffer = cv2.imencode(".jpg", image_data)
        if not is_success: return
        payload = {'chat_id': chat_id, 'caption': message, 'parse_mode': 'Markdown'}
        files = {'photo': ('capture.jpg', buffer.tobytes(), 'image/jpeg')}
        requests.post(url, data=payload, files=files, timeout=30)
    except Exception as e:
        print(f"⚠️ Telegram Error: {e}")

# --- LOGIC MỚI: TẠO FOLDER CON & UPLOAD ---

def get_or_create_branch_folder(service, branch_id, branch_name):
    """
    Tìm xem thư mục con 'BranchID - BranchName' có tồn tại trong Folder Gốc không.
    Nếu chưa -> Tạo mới.
    Trả về ID của thư mục con đó.
    """
    folder_name = f"{branch_id} - {branch_name}"
    
    # 1. Tìm kiếm thư mục trong folder gốc
    query = f"mimeType='application/vnd.google-apps.folder' and name='{folder_name}' and '{GOOGLE_DRIVE_FOLDER_ID}' in parents and trashed=false"
    try:
        results = service.files().list(q=query, fields="files(id, name)").execute()
        files = results.get('files', [])

        if files:
            # Nếu đã có, lấy ID cũ
            return files[0]['id']
        else:
            # Nếu chưa có, tạo mới
            file_metadata = {
                'name': folder_name,
                'mimeType': 'application/vnd.google-apps.folder',
                'parents': [GOOGLE_DRIVE_FOLDER_ID]
            }
            folder = service.files().create(body=file_metadata, fields='id').execute()
            print(f"📁 Đã tạo thư mục mới trên Drive: {folder_name}")
            return folder.get('id')
    except Exception as e:
        print(f"⚠️ Lỗi khi tìm/tạo folder: {e}")
        return GOOGLE_DRIVE_FOLDER_ID # Fallback về thư mục gốc nếu lỗi

def upload_image_to_drive(image_data, cam_name, branch_id, branch_name):
    """
    Upload ảnh vào đúng thư mục chi nhánh và lấy Link.
    """
    service = get_drive_service()
    if not service: return None

    try:
        # 1. Lấy ID thư mục con (Tự động tạo nếu chưa có)
        if not branch_name: branch_name = "Unknown Branch"
        target_folder_id = get_or_create_branch_folder(service, branch_id, branch_name)

        # 2. Xử lý ảnh
        is_success, buffer = cv2.imencode(".jpg", image_data)
        if not is_success: return None
        file_stream = io.BytesIO(buffer.tobytes())
        
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_cam_name = "".join([c if c.isalnum() else "_" for c in cam_name])
        file_name = f"{safe_cam_name}_{timestamp_str}.jpg"

        # 3. Metadata
        file_metadata = {
            'name': file_name,
            'parents': [target_folder_id] 
        }

        # 4. Upload
        media = MediaIoBaseUpload(file_stream, mimetype='image/jpeg', resumable=True)
        file = service.files().create(
            body=file_metadata, 
            media_body=media, 
            fields='id, webViewLink'
        ).execute()

        # 5. Set quyền Public (để Supabase/Web xem được)
        try:
            service.permissions().create(
                fileId=file.get('id'),
                body={'role': 'reader', 'type': 'anyone'}
            ).execute()
        except: pass

        return file.get('webViewLink')

    except Exception as e:
        print(f"⚠️ Drive Upload Error: {e}")
        return None

def log_error_to_supabase(branch_id, branch_name, cam_name, error_code, error_msg, image_data):
    """
    Logic tổng hợp: Upload Drive -> Lấy Link -> Ghi Database
    """
    try:
        # Bước 1: Upload lên Drive (vào folder chi nhánh)
        drive_link = None
        if image_data is not None:
            drive_link = upload_image_to_drive(image_data, cam_name, branch_id, branch_name)

        # Bước 2: Ghi vào DB
        data = {
            "branch_id": str(branch_id),
            "camera_name": str(cam_name),
            "raw_error_code": str(error_code),
            "raw_error_message": str(error_msg),
            "image_url": drive_link,
            "status": "pending"
        }

        supabase.table("camera_raw_errors").insert(data).execute()
        
        link_display = drive_link if drive_link else "N/A"
        print(f"✅ [DB & Drive] Đã ghi lỗi '{error_code}' | Link: {link_display}")

    except Exception as e:
        print(f"❌ LỖI SUPABASE/DRIVE: {e}")