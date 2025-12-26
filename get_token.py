import os
from google_auth_oauthlib.flow import InstalledAppFlow

# Quyền truy cập Google Drive
SCOPES = ['https://www.googleapis.com/auth/drive']

def main():
    if not os.path.exists('credentials.json'):
        print("❌ LỖI: Không tìm thấy file 'credentials.json'. Hãy tải loại OAuth Client ID từ Google Cloud.")
        return

    # Mở trình duyệt để bạn đăng nhập
    flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
    creds = flow.run_local_server(port=0)

    # Lưu file token.json (Đây là chìa khóa để chạy sau này)
    with open('token.json', 'w') as token:
        token.write(creds.to_json())
    
    print("✅ ĐĂNG NHẬP THÀNH CÔNG! Đã tạo file 'token.json'.")
    print("Bây giờ bạn có thể chạy main.py mà không lo lỗi dung lượng.")

if __name__ == '__main__':
    main()