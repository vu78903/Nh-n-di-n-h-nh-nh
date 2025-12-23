import streamlit as st
import cv2
import numpy as np
import joblib
from skimage.feature import hog
from PIL import Image
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, 'model.pkl')


# CẤU HÌNH

IMG_SIZE = (128, 128)
CATEGORIES = ['sunflower', 'balloon', 'car'] 

# HÀM RESIZE
def resize_pad(img, target_size):
    old_size = img.shape[:2]
    ratio = min(target_size[0]/old_size[0], target_size[1]/old_size[1])
    new_size = tuple([int(x*ratio) for x in old_size])
    
    img = cv2.resize(img, (new_size[1], new_size[0]))
    
    delta_w = target_size[1] - new_size[1]
    delta_h = target_size[0] - new_size[0]
    top, bottom = delta_h//2, delta_h-(delta_h//2)
    left, right = delta_w//2, delta_w-(delta_w//2)
    
    new_img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    return new_img

# LOAD MODEL
try:
    model = joblib.load(MODEL_PATH)
except:
    st.error("⚠️ Lỗi: Chưa tìm thấy file 'model.pkl'. Vui lòng chạy file main.py để train model trước!")
    st.stop()

def process_and_predict(image_pil):
    # Chuyển từ PIL (RGB) sang Numpy 
    img_array = np.array(image_pil)
    
    # Chuyển về ảnh xám (OpenCV dùng BGR/Gray)
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array

    # Resize
    resized_img = resize_pad(gray, IMG_SIZE)
    
    # Rút trích HOG
    fd = hog(resized_img, orientations=9, pixels_per_cell=(16, 16),
             cells_per_block=(2, 2), visualize=False)
    
    # Reshape thành vector 1 dòng
    fd = fd.reshape(1, -1)
    
    # Dự đoán
    prediction = model.predict(fd)
    probability = model.predict_proba(fd)
    
    return CATEGORIES[prediction[0]], np.max(probability)

# UI streamlit
st.set_page_config(page_title="Phân loại ảnh Demo")

st.title("Demo Phân Loại Ảnh (HOG + SVM)")
st.markdown("""
Ứng dụng nhận diện đối tượng dựa trên hình dáng (HOG Features).
Các lớp nhận diện: **Car, Ballon, SunFlower**.
""")

uploaded_file = st.file_uploader("Tải ảnh lên tại đây...", type=["jpg", "png", "jpeg", "webp"])

if uploaded_file is not None:
    # Hiển thị ảnh
    image = Image.open(uploaded_file)

    st.image(image, caption='Ảnh đầu vào', use_container_width=True)
    
    if st.button('🔍 Phân tích & Dự đoán', type="primary"):
        with st.spinner('Đang xử lý hình ảnh...'):
            label, score = process_and_predict(image)
            
        # Hiển thị kết quả
        if score > 0.7:
            st.success(f"Kết quả dự đoán: **{label.upper()}**")
        else:
            st.warning(f"Kết quả dự đoán: **{label.upper()}** (Độ tin cậy thấp)")
            
        st.info(f"Độ tin cậy của mô hình: **{score*100:.2f}%**")