# Đồ án Giữa kỳ: Dự đoán Ý định Mua hàng của Người mua sắm Trực tuyến

## 1. Giới thiệu chung
Đồ án tập trung vào việc xây dựng quy trình khai phá dữ liệu và học máy để dự đoán ý định mua hàng của người dùng trên trang thương mại điện tử dựa trên biến mục tiêu nhị phân **Revenue** (`True`: Có mua hàng / `False`: Không mua hàng).

### Phạm vi thực hiện trong giai đoạn giữa kỳ:
1. **Phần 2.1:** Tiền xử lý dữ liệu.
2. **Phần 2.2:** Phân tích dữ liệu khám phá (EDA) và Giảm chiều dữ liệu.
3. **Thực nghiệm mô hình:** Huấn luyện và đánh giá các bài toán phân loại sử dụng **Naive Bayes (GaussianNB)** và **Logistic Regression**.

---

## 2. Thông tin thành viên và Phân công công việc

| MSSV | Họ và tên | Phần việc phụ trách |
| :--- | :--- | :--- |
| 24002037 | Phạm Trung Kiên | Tiền xử lý dữ liệu và Giảm chiều dữ liệu bằng **SVD** |
| 24002099 | Nguyễn Đức Tuân | Giảm chiều dữ liệu bằng **PCA** & Huấn luyện mô hình **Logistic Regression** |
| 24002055 | Nguyễn Tuấn Minh | Giảm chiều dữ liệu bằng **LDA** & Huấn luyện mô hình **Gaussian Naive Bayes (GaussianNB)** |

---

## 3. Dữ liệu và Hướng dẫn tải

1. Tên bộ dữ liệu: Online Shoppers Purchasing Intention Dataset
2. Nguồn dữ liệu (UCI Machine Learning Repository): [Tải dữ liệu tại đây](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
3. Hướng dẫn tải:
    1. Truy cập đường dẫn phía trên.
    2. Nhấn nút **Download** (ở góc trên bên phải trang) để tải tệp nén `.zip` về máy.
    3. Giải nén tệp vừa tải để lấy tệp dữ liệu chính có tên là `online_shoppers_intention.csv`.

---

## 4. Hướng dẫn chạy Notebook

Đặt notebook này, `online_shoppers_intention.csv` vào cùng một thư mục, sau đó chạy các ô theo thứ tự. Các kết quả và biểu đồ hiển thị được lưu từ một lần chạy trước đó; hãy chạy lại notebook nếu bạn cần kiểm chứng chúng trên môi trường phần mềm cục bộ của mình.

---

## 4. Tổ chức thư mục và Kịch bản thực nghiệm

### Ghi chú của nhóm
1. Nếu chạy trên Google Colab, hãy comment ô `pip install` lại do Google Colab đã cung cấp và cài đặt sẵn tất cả các thư viện này.
2. Nếu chạy trên môi trường Jupyter Notebook hay VSCode (kèm extensions), để thuận tiện thì nhóm đã liệt kê các thư viện cần dùng để chạy. Vậy nên file `requirements.txt` vẫn còn ở đó, nhưng không cần thiết phải đính kèm nữa.
3. Để thuận tiện trong quá trình chạy lại Notebook này, bọn em đã đính kèm luôn code của file `preprocess_data.py` riêng biệt đó vào đây. Vậy nên file `preprocess_data.py` vẫn còn ở đó, nhưng không cần thiết phải đính kèm nữa.

### Cấu trúc thư mục dự án
Để đảm bảo mã nguồn hoạt động chính xác, vui lòng sắp xếp toàn bộ các tệp tin vào **cùng một thư mục gốc** theo cấu trúc sau:

```text
project_folder/
├── online_shoppers_intention.csv   # (Bắt buộc) Tệp dữ liệu gốc tải từ UCI
├── preprocess_data.py              # (Đã đính kèm vào code trong Notebook) Module xử lý và làm sạch dữ liệu
├── requirements.txt                # (Đã đính kèm vào code trong Notebook) Danh sách các thư viện cần thiết
└── main_notebook.ipynb             # (Bắt buộc) Notebook chính chứa toàn bộ quy trình thực nghiệm
```