# DACSN-Gradient-Descent-Visualizer
Đồ án cơ sở ngành: Tìm hiểu thuật toán giảm đạo hàm và lập trình minh họa trong môi trường đồ họa

## Giới thiệu
Ứng dụng minh họa và so sánh hai thuật toán trên hàm một biến f(x):
- Gradient Descent (GD) thường
- Gradient Descent + Momentum

Người dùng tự nhập hàm số, chọn learning rate (η), hệ số momentum (β), điểm bắt đầu x₀
và xem đường đi của điểm tối ưu trên đồ thị. Có thể xuất kết quả ra file GIF.

## Yêu cầu
- Python 3.12 trở lên
- Thư viện: numpy, sympy, matplotlib, pillow, customtkinter (xem requirements.txt)
- Linux: có thể cần `sudo apt install python3-tk`

## Cài đặt và chạy
python -m pip install -r requirements.txt
python src/app.py

## Cấu trúc thư mục
src/
├── app.py               # Giao diện (customtkinter) và xử lý sự kiện
├── visualizer.py        # Vẽ đồ thị, hoạt ảnh, xuất GIF (matplotlib)
└── gradient_descent.py  # Đọc hàm số (sympy) và cài đặt GD / Momentum

## Cách nhập hàm số
- Biến duy nhất là `x`; dùng `^` cho lũy thừa, ví dụ `x^2 + 5sin(x)`
- Hỗ trợ: sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, exp, ln, log, sqrt, abs, pi, e
- Cho phép nhân ngầm (`5sin(x)`, `2x`) và `|x|` cho giá trị tuyệt đối
- Nếu hàm đi xuống −∞ ở hai đầu (ví dụ `-x^2`), chương trình tự lật dấu để có cực tiểu

## Thành viên / Giảng viên hướng dẫn
(Nguyễn Phước Ngưỡng Gia Bảo, MSSV: 66130204, GVHD: Nguyễn Đình Hưng)