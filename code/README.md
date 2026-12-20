# Mã nguồn xử lý dữ liệu và xây dựng mô hình (Phụ lục D)

Các script được đánh số theo thứ tự chạy. Đường dẫn trong script trỏ tới cấu trúc thư mục gốc của dự án (`01_data`, `04_tables`, `03_figures`), nên file ở đây dùng để đọc và tham khảo, không chạy trực tiếp trong repo này.

| Script | Việc làm |
|---|---|
| 01_clean_reviews.py | Làm sạch review Google Maps |
| 02_eda_reviews.py | Thống kê mô tả (EDA) |
| lab_validation_labels.py | Nhãn tay 150 review kiểm chứng |
| absa_lexicon.py | Từ điển và bộ phân tích khía cạnh tiếng Việt |
| 03_validate_absa.py | Đánh giá từ điển trên tập dev/test |
| 04_apply_absa.py | Áp dụng cho 2.252 review tiếng Việt |
| 05_model_low_star.py | Odds ratio, so sánh mô hình, độ bền |
| 06_export_validation_for_review.py | Xuất file Excel để người kiểm tra nhãn |
| 07_tiktok_mo_ta.py | Phân loại và mô tả video TikTok |
| 08_prepare_dashboard_data.py | Gom dữ liệu cho dashboard |
| 09_chup_dashboard.py | Chụp ảnh dashboard cho phụ lục |

`validation/` chứa mẫu 150 review, nhãn tay và file Excel đối chiếu nhãn với dự đoán của từ điển.
