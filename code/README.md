# Mã nguồn phân tích (Phụ lục D)

Toàn bộ code phân tích nằm trong một file: `analysis.py`. File gồm hai phần: từ điển phân tích khía cạnh (ABSA) và các bước phân tích.

| Bước | Việc làm |
|---|---|
| clean | Làm sạch review Google Maps |
| eda | Thống kê mô tả |
| labels, validate | Nhãn tay 150 review và đánh giá từ điển trên tập dev/test |
| absa | Áp dụng từ điển cho 2.252 review tiếng Việt |
| model | Odds ratio, so sánh mô hình, độ bền |
| export_check | Xuất file Excel để người kiểm tra nhãn |
| tiktok | Phân loại và mô tả video TikTok |
| dashboard | Gom dữ liệu cho dashboard |

Chạy từ thư mục gốc của dự án (có `01_data`, `03_figures`, `04_tables`): `py -I -X utf8 02_code/analysis.py [bước]`. Không có tên bước thì chạy tất cả. Đường dẫn trong script trỏ tới cấu trúc thư mục gốc đó, nên bản trong repo này dùng để đọc và tham khảo.

`validation/` chứa mẫu 150 review, nhãn tay và file Excel đối chiếu nhãn với dự đoán của từ điển.
