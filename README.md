# Đề tài 14 Phân loại nấm độc và nấm ăn được

Bộ mã nguồn phân loại nhị phân trên dữ liệu UCI Mushroom. Nhãn `e` nghĩa là ăn được theo bộ dữ liệu. Nhãn `p` gồm nấm độc và mẫu chưa rõ khả năng ăn được. Kết quả dùng để đánh giá trên dữ liệu UCI. Mẫu nấm thật cần được chuyên gia xác định trước khi dùng làm thực phẩm.

## Cấu trúc thư mục

```text
03_SourceCode/
├── data/
│   ├── mushroom.zip
│   └── example_input.json
├── notebooks/
│   ├── 01_EDA_Preprocessing.ipynb
│   └── 02_Modeling_Evaluation.ipynb
├── models/
│   ├── best_model.joblib
│   └── evaluation.json
├── baseline.py
├── mushroom_data.py
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

`data/mushroom.zip` chứa dữ liệu và bảng mã gốc. `mushroom_data.py` dùng chung quy trình làm sạch và chia tập cho hai notebook. `baseline.py` lưu thuật toán Categorical Naive Bayes của báo cáo buổi 4. `train.py` chọn cấu hình bằng kiểm định chéo và xuất pipeline đã huấn luyện.

Nguồn dữ liệu có thể tải lại nếu cần. [UCI Mushroom Dataset](https://doi.org/10.24432/C5959T) · [Tải tệp ZIP từ UCI](https://archive.ics.uci.edu/static/public/73/mushroom.zip)

## 1. Cài đặt trên Windows

Mở PowerShell tại thư mục `03_SourceCode`. Dùng Python 3.12 và tạo môi trường riêng.

```powershell
py -3.12 -m venv .venv
$mushroomPython = '.\.venv\Scripts\python.exe'
& $mushroomPython -m pip install -r requirements.txt
```

## 2. Xem và chạy lại notebook

Mở thư mục `03_SourceCode` trong VS Code có extension Jupyter. Chọn kernel `.venv` rồi chọn **Run All** theo thứ tự bên dưới. Các notebook đã lưu kết quả để có thể xem trực tiếp.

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

Dùng mô hình đã có sẵn để thử mẫu đầu tiên của tập kiểm thử.

```powershell
& $mushroomPython -X utf8 predict.py --test-row 1
```

Số thứ tự bắt đầu từ 1. Đầu ra có `actual_label` và `predicted_label` để đối chiếu. Có thể thử một đối tượng JSON theo định dạng trong `data/example_input.json`.

```powershell
& $mushroomPython -X utf8 predict.py --input data/example_input.json
```

Tệp JSON chỉ chứa tên đặc trưng và mã danh mục UCI. Dùng mã `?` nếu giá trị gốc cuống bị thiếu. Trường `veil-type` là cột hằng nên được bỏ qua khi suy luận.
