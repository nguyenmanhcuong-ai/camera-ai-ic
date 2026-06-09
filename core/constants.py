# core/constants.py

# --- Tên file cấu hình ---
APP_CONFIG_FILE = 'config_svh.json'

# --- Cấu hình hiển thị ---
DISPLAY_WIDTH = 400
DISPLAY_HEIGHT = 280
FOCUSED_DISPLAY_WIDTH = 960
FOCUSED_DISPLAY_HEIGHT = 720

# --- Cấu hình chung ---
MODEL_PATH = "best_icool_2805.pt" # Hoặc .onnx nếu bạn đang dùng

# --- Cấu hình tối ưu hóa ---
MOTION_DETECTION_THRESHOLD = 500
AI_COOLDOWN_SECONDS = 3

# Ngưỡng mặc định (cho người: customer, employee)
CONFIDENCE_THRESHOLD = 0.50 

# Ngưỡng cao hơn cho vật dụng (menu, micro, xô đá) ===
CONFIDENCE_THRESHOLD_ITEMS = 0.70

# === CẤU HÌNH SUPABASE ===
SUPABASE_URL = "https://ftfgqiczqxwoajjbosmm.supabase.co" # Thay bằng URL dự án của bạn
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImZ0ZmdxaWN6cXh3b2FqamJvc21tIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NjQ4Mjg3MTMsImV4cCI6MjA4MDQwNDcxM30.iYjOdECEqHT9Crf2rfKoaap9kJWwqz5RimAsbB6gkyI" # Thay bằng Service Role Key (để có quyền ghi) hoặc Anon Key (nếu đã set RLS)

# === CẤU HÌNH GOOGLE DRIVE ===
# Tên file JSON
GOOGLE_SERVICE_ACCOUNT_FILE = 'camera-ai-480304-2e87e700e12f.json' 
# ID thư mục trên Drive
GOOGLE_DRIVE_FOLDER_ID = '10xsakilyaUjIe8XsQaHJ1No2e4FXaRmJ'

# ==============================================================

CLASS_MAPPING = {
    0: 'customer',
    1: 'employee',
    2: 'ice bucket',
    3: 'menu',
    4: 'micro'
}

# Các hằng số tên class
CLASS_CUSTOMER = 'customer'
CLASS_STAFF = 'employee'
CLASS_ICE_BUCKET = 'ice bucket'
CLASS_MENU = 'menu'
CLASS_MICRO = 'micro'

# --- Mặc định cảnh báo theo rule_type (sửa một chỗ; JSON chỉ cần rule_type + roi_coords) ---
# COUNTER_MONITOR: text + giây chỉ định trong check_counter_monitor (không khai báo thêm ở đây).
RULE_ALERT_DEFAULTS = {
    "NO_STAFF_WITH_CUSTOMER": {
        "error_name": "Không có nhân viên tiếp đón khách/tiễn khách",
        "threshold_seconds": 5,
    },
    "NO_STAFF_WITH_CUSTOMER_ELEVATOR": {
        "error_name": "Không có nhân viên đón/tiễn khách ở thang máy",
        "threshold_seconds": 5,
    },
    "CUSTOMER_NEEDS_ASSISTANCE": {
        "error_name": "Không có nhân viên hỗ trợ khách",
        "threshold_seconds": 0.01,
    },
}