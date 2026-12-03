# Đề tài 14 Phân loại nấm độc và nấm ăn được

Bộ mã nguồn phân loại nhị phân trên dữ liệu UCI Mushroom. Nhãn `e` nghĩa là ăn được theo bộ dữ liệu. Nhãn `p` gồm nấm độc và mẫu chưa rõ khả năng ăn được. Kết quả dùng để đánh giá trên dữ liệu UCI. Mẫu nấm thật cần được chuyên gia xác định trước khi dùng làm thực phẩm.

## Cấu trúc thư mục

```text
Nhom-14-PhanLoaiNam-68PM12/
├── data/
│   ├── mushroom.zip
│   └── example_input.json
├── notebooks/
│   ├── 01_EDA_Preprocessing.ipynb
│   └── 02_Modeling_Evaluation.ipynb
├── models/
│   ├── best_model.joblib
│   └── evaluation.json
├── web_demo/
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   ├── forest.js
│   └── model_data.js
├── baseline.py
├── export_web_demo.py
├── mushroom_data.py
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

`data/mushroom.zip` chứa dữ liệu và bảng mã gốc. `mushroom_data.py` dùng chung quy trình làm sạch và chia tập cho hai notebook. `baseline.py` lưu thuật toán Categorical Naive Bayes của báo cáo buổi 4. `train.py` chọn cấu hình bằng kiểm định chéo và xuất pipeline đã huấn luyện.

Nguồn dữ liệu có thể tải lại nếu cần. [UCI Mushroom Dataset](https://doi.org/10.24432/C5959T) · [Tải tệp ZIP từ UCI](https://archive.ics.uci.edu/static/public/73/mushroom.zip)

## 1. Cài đặt trên Windows

Mở PowerShell trong thư mục chứa `predict.py`. Dùng Python 3.12 và tạo môi trường riêng.

```powershell
py -3.12 -m venv .venv
$mushroomPython = '.\.venv\Scripts\python.exe'
& $mushroomPython -m pip install -r requirements.txt
```

## 2. Xem và chạy lại notebook

Mở thư mục dự án trong VS Code có extension Jupyter. Chọn kernel `.venv` rồi chọn **Run All** theo thứ tự bên dưới. Các notebook đã lưu kết quả để có thể xem trực tiếp.

1. `01_EDA_Preprocessing.ipynb` kiểm tra nhãn, giá trị thiếu, trùng lặp, biểu đồ và tập dữ liệu 80/20.
2. `02_Modeling_Evaluation.ipynb` tinh chỉnh Decision Tree, Random Forest và Logistic Regression bằng 5 fold trên tập huấn luyện. Notebook đánh giá cấu hình đã chọn trên tập kiểm thử và lưu lại mô hình.

Có thể huấn luyện lại bằng PowerShell từ cùng thư mục.

```powershell
& $mushroomPython -X utf8 train.py
```

Mô hình và chỉ số được xuất vào `models/`. GridSearch chọn cấu hình có ít FP nhất trên các fold xác thực, sau đó ưu tiên recall lớp `e` và Accuracy. Trong đề tài, FP là mẫu `p` bị dự đoán thành `e`.

Kết quả trên cùng **1.625 mẫu kiểm thử UCI**.

| Mô hình | Accuracy | FP | FN |
| --- | ---: | ---: | ---: |
| Categorical Naive Bayes của buổi 4 | 94,83% | 77 | 7 |
| Random Forest được chọn qua CV | 100% | 0 | 0 |

Random Forest dùng 100 cây, `max_depth=8` và `min_samples_leaf=1`. Logistic Regression với `C=10` đồng hạng theo ba chỉ số CV. Khi đồng hạng, quy trình lấy cấu hình xuất hiện trước trong lưới. Xem chỉ số kiểm thử và kết quả CV của 19 cấu hình trong `models/evaluation.json`.

## 3. Chạy suy luận

Dùng mô hình đã lưu để thử hai mẫu đầu tiên của tập kiểm thử.

```powershell
& $mushroomPython -X utf8 predict.py --test-row 1
& $mushroomPython -X utf8 predict.py --test-row 2
```

Mẫu 1 cho nhãn `p` và mẫu 2 cho nhãn `e`. Đối chiếu `actual_label` (nhãn UCI) với `predicted_label` (nhãn máy đoán). Có thể thử một đối tượng JSON theo định dạng trong `data/example_input.json`.

```powershell
& $mushroomPython -X utf8 predict.py --input data/example_input.json
```

Tệp JSON chỉ chứa tên đặc trưng và mã danh mục UCI. Dùng mã `?` nếu giá trị gốc cuống bị thiếu. Trường `veil-type` là cột hằng nên được bỏ qua khi suy luận.

## 4. Mở giao diện web demo

Tải mã nguồn về máy rồi mở `web_demo/index.html` bằng Chrome hoặc Edge. Trang chạy trực tiếp từ các tệp trong thư mục.

1. Chọn **Mẫu 1**, **Mẫu 2** hoặc nhập số thứ tự rồi bấm **Hiện mẫu**.
2. Xem các thuộc tính của mẫu và bấm **Chạy dự đoán**.
3. Đối chiếu nhãn máy đoán với nhãn UCI ở bên phải.

Trang dùng bản xuất của Random Forest từ `models/best_model.joblib` để tính dự đoán ngay trong trình duyệt. Khối đánh giá tổng hợp kết quả trên tập kiểm thử UCI.

Sau khi huấn luyện lại Random Forest, cập nhật mô hình của trang bằng lệnh sau trong thư mục chứa `predict.py`.

```powershell
& $mushroomPython -X utf8 export_web_demo.py
```
