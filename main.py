import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# --- CẤU HÌNH ---
# Đảm bảo bạn đã chạy file tool_chia_train_test.py trước khi chạy file này
TRAIN_DIR = 'dataset_split/train'
TEST_DIR = 'dataset_split/test'

# CẬP NHẬT: Danh sách các lớp (Theo như bạn yêu cầu trước đó)
CATEGORIES = ['sunflower', 'balloon', 'car']
IMG_SIZE = (128, 128)
MODEL_PATH = 'model.pkl'


# --- HÀM 1: RESIZE CÓ PADDING (CHỐNG MÉO ẢNH) ---
def resize_pad(img, target_size):
    old_size = img.shape[:2]
    ratio = min(target_size[0] / old_size[0], target_size[1] / old_size[1])
    new_size = tuple([int(x * ratio) for x in old_size])

    img = cv2.resize(img, (new_size[1], new_size[0]))

    delta_w = target_size[1] - new_size[1]
    delta_h = target_size[0] - new_size[0]
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)

    # Chèn viền đen
    new_img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    return new_img


# --- HÀM 2: TẢI VÀ XỬ LÝ DỮ LIỆU ---
def load_data(data_directory):
    print(f"⚡ Đang tải dữ liệu từ: {data_directory}")
    data = []
    labels = []
    valid_images = [".jpg", ".jpeg", ".png", ".bmp"]

    if not os.path.exists(data_directory):
        print(f"❌ Lỗi: Không tìm thấy thư mục '{data_directory}'")
        return np.array([]), np.array([])

    for category in CATEGORIES:
        path = os.path.join(data_directory, category)
        try:
            class_num = CATEGORIES.index(category)
        except ValueError:
            print(f"⚠️ Cảnh báo: Thư mục '{category}' không nằm trong danh sách CATEGORIES. Bỏ qua.")
            continue

        if not os.path.exists(path):
            print(f"⚠️ Cảnh báo: Không thấy thư mục con '{category}'")
            continue

        for img_name in os.listdir(path):
            ext = os.path.splitext(img_name)[1].lower()
            if ext not in valid_images: continue

            try:
                img_path = os.path.join(path, img_name)
                img = cv2.imread(img_path)

                if img is not None:
                    # 1. Chuyển xám
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    # 2. Resize chuẩn
                    resized = resize_pad(gray, IMG_SIZE)

                    # 3. Rút trích HOG (Tham số tối ưu cho ảnh 128x128)
                    fd = hog(resized, orientations=9, pixels_per_cell=(16, 16),
                             cells_per_block=(2, 2), visualize=False)

                    data.append(fd)
                    labels.append(class_num)

                    # 4. Data Augmentation (Chỉ áp dụng cho tập TRAIN)
                    # Lật ngang ảnh để tăng dữ liệu
                    if 'train' in data_directory:
                        flip_gray = cv2.cvtColor(cv2.flip(img, 1), cv2.COLOR_BGR2GRAY)
                        flip_resized = resize_pad(flip_gray, IMG_SIZE)
                        fd_flip = hog(flip_resized, orientations=9, pixels_per_cell=(16, 16),
                                      cells_per_block=(2, 2), visualize=False)
                        data.append(fd_flip)
                        labels.append(class_num)

            except Exception as e:
                pass

    print(f"   -> Đã tải {len(data)} mẫu.")
    return np.array(data), np.array(labels)


# --- CHƯƠNG TRÌNH CHÍNH (MAIN) ---

# 1. Load dữ liệu
X_train, y_train = load_data(TRAIN_DIR)
X_test, y_test = load_data(TEST_DIR)

if len(X_train) == 0 or len(X_test) == 0:
    print("❌ Lỗi: Dữ liệu trống. Hãy chạy file tool_chia_train_test.py trước!")
    exit()

# 2. Huấn luyện mô hình
print("\n>>> ĐANG HUẤN LUYỆN MÔ HÌNH SVM...")
model = SVC(kernel='rbf', C=10, gamma='scale', probability=True)
model.fit(X_train, y_train)

print("✅ Huấn luyện xong! Đang lưu model...")
joblib.dump(model, MODEL_PATH)

# 3. Đánh giá và Hiển thị Ma trận nhầm lẫn
print("\n>>> KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST:")
y_pred = model.predict(X_test)

# In độ chính xác
acc = accuracy_score(y_test, y_pred)
print(f"⭐ Độ chính xác (Accuracy): {acc * 100:.2f}%")

print("\n--- Báo cáo chi tiết ---")
print(classification_report(y_test, y_pred, target_names=CATEGORIES))

# --- VẼ MA TRẬN NHẦM LẪN (PHẦN BẠN CẦN) ---
print("Đang hiển thị biểu đồ...")
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))  # Kích thước biểu đồ
sns.heatmap(cm,
            annot=True,  # Hiển thị con số trong ô
            fmt='d',  # Định dạng số nguyên (không dùng 1e2..)
            cmap='Blues',  # Tông màu xanh
            xticklabels=CATEGORIES,  # Tên cột (Dự đoán)
            yticklabels=CATEGORIES)  # Tên hàng (Thực tế)

plt.xlabel('Dự đoán (Predicted)', fontsize=12)
plt.ylabel('Thực tế (Actual)', fontsize=12)
plt.title('Ma trận nhầm lẫn (Confusion Matrix)', fontsize=15)
plt.show()