import io
import numpy as np
import streamlit as st
from PIL import Image
import warnings
warnings.filterwarnings("ignore")
np.seterr(all="ignore")

from segmentation.kmeans import kmeans_manual
from segmentation.otsu import apply_otsu
from segmentation.utils import read_image_or_csv  # dùng bản có do_resize, target_max_size

# ================== CẤU HÌNH APP ==================
st.set_page_config(page_title="Image Segmentation (Otsu & K-means)", layout="wide")
st.title("Image Segmentation – Otsu & K-means")

# ================== INPUT FILE ==================
uploaded = st.file_uploader(
    "Chọn file ảnh hoặc CSV",
    type=["png", "jpg", "jpeg", "csv"]
)

# ================== CHỌN RESIZE / KHÔNG RESIZE ==================
resize_mode = st.selectbox(
    "Chế độ kích thước ảnh",
    ["Giữ nguyên kích thước gốc", "Resize (giới hạn cạnh dài)"]
)

do_resize = False
target_max_size = None

if resize_mode == "Resize (giới hạn cạnh dài)":
    do_resize = True
    target_max_size = st.slider(
        "Cạnh dài tối đa sau khi resize (px)",
        min_value=128,
        max_value=1024,
        value=512,
        step=64
    )

# ================== CHỌN THUẬT TOÁN ==================
algo = st.radio(
    "Chọn thuật toán phân đoạn",
    ["Otsu", "K-means"],
    horizontal=True
)

# ================== XỬ LÝ CHÍNH ==================
if uploaded is not None:
    # Đọc ảnh / CSV (kèm resize nếu chọn)
    img_rgb, gray = read_image_or_csv(
        uploaded,
        do_resize=do_resize,
        target_max_size=target_max_size if do_resize else 512
    )

    h, w = gray.shape[:2]
    st.write(f"**Kích thước ảnh sau khi đọc**: {w} × {h} (W × H)")

    # ------------------ OTSU ------------------
    if algo == "Otsu":
        st.subheader("Phân đoạn bằng thuật toán Otsu")

        # Gọi apply_otsu, chấp nhận cả dạng trả về mask hoặc (mask, ...)
        result = apply_otsu(gray)
        if isinstance(result, tuple):
            mask_otsu = result[0]
        else:
            mask_otsu = result

        # Đảm bảo kiểu dữ liệu đúng
        mask_otsu = np.uint8(mask_otsu)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(img_rgb, caption="Ảnh gốc (RGB)", use_container_width=True)

        with col2:
            st.image(gray, caption="Ảnh xám", use_container_width=True, clamp=True)

        with col3:
            st.image(mask_otsu, caption="Ảnh mask Otsu ", use_container_width=True, clamp=True)

        # Nút tải ảnh mask
        buf_mask = io.BytesIO()
        Image.fromarray(mask_otsu).save(buf_mask, format="PNG")
        st.download_button(
            "Tải ảnh mask Otsu (PNG)",
            data=buf_mask.getvalue(),
            file_name="otsu_mask.png",
            mime="image/png"
        )

    # ------------------ K-MEANS ------------------
    elif algo == "K-means":
        st.subheader("Phân đoạn bằng phân cụm K-means")

        K_value = st.slider(
            "Số cụm K",
            min_value=2,
            max_value=10,
            value=3,
            step=1
        )

        max_iter = st.slider(
            "Số vòng lặp tối đa",
            min_value=5,
            max_value=50,
            value=20,
            step=5
        )

        segmented_kmeans, labels_img = kmeans_manual(
            img_rgb,
            K=K_value,
            max_iter=max_iter
        )

        # Hiển thị 2 ảnh trên cùng 1 hàng: gốc – K-means
        col1, col2 = st.columns(2)

        with col1:
            st.image(img_rgb, caption="Ảnh gốc (RGB)", use_column_width=True)

        with col2:
            st.image(
                segmented_kmeans,
                caption=f"Ảnh sau phân cụm K-means (K = {K_value})",
                use_column_width=True
            )

        # Nút tải ảnh K-means
        buf2 = io.BytesIO()
        Image.fromarray(segmented_kmeans).save(buf2, format="PNG")
        st.download_button(
            "Tải ảnh K-means segmented (PNG)",
            data=buf2.getvalue(),
            file_name=f"kmeans_K{K_value}_segmented.png",
            mime="image/png"
        )

else:
    st.info("Hãy upload một file ảnh hoặc CSV để bắt đầu.")
