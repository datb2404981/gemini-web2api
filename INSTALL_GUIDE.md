# Hướng dẫn cài đặt & sử dụng (Windows / macOS)

## 1. Cài đặt trên Windows (1-click)
1. Cài **Python 3.10+** (khi cài nhớ tick **Add Python to PATH**) và **Git**.
2. Clone repo này về máy:
   ```cmd
   git clone https://github.com/datb2404981/gemini-web2api.git
   cd gemini-web2api
   ```
3. Nháy đúp file **`start-windows.bat`** (hoặc chạy trong CMD/PowerShell). Script sẽ tự tạo `.venv`, cài `httpx`, tạo `config.json` và chạy server tại `http://127.0.0.1:8081/v1` (API key mặc định: `sk-gemini`).

## 2. Dùng tài khoản Gemini Pro (khuyên dùng)
1. Mở Chrome → `chrome://extensions` → bật **Developer mode** → **Load unpacked** → chọn thư mục `gemini-cookie-sync-extension` trong repo.
2. Mở `https://gemini.google.com/app` (đã đăng nhập tài khoản Gemini Pro) → Refresh trang.
3. Bấm icon extension → **Inspect session** → **Export `gemini-auth.json`**.
4. Chép file `gemini-auth.json` vừa tải vào thư mục gốc `gemini-web2api/`, rồi cập nhật `config.json`:
   - `"cookie_file": "./gemini-auth.json"`
   - `"auth_user"`, `"xsrf_token"`, `"gemini_bl"` lấy từ `gemini-auth.json` (xem thêm `gemini-cookie-sync-extension/SETUP.md`).

## 3. Kết nối với Zed / OpenCode
- **Base URL:** `http://127.0.0.1:8081/v1`
- **API Key:** `sk-gemini`
- **Models hỗ trợ `reasoning_effort` (`none` / `low` / `medium` / `high` / `xhigh`):**
  - `gemini-4-hydrogen` (Pro mode)
  - `gemini-4-neon` (Fast mode)
  - `gemini-4-hydrogen-thinking` (Thinking mode)

> Lưu ý: Không chia sẻ hoặc commit `config.json` và `gemini-auth.json` lên Git vì chứa cookie phiên đăng nhập của bạn.
