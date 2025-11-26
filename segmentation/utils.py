import numpy as np
from PIL import Image

def rgb_to_gray(img_rgb):
    gray = np.dot(img_rgb[..., :3], [0.299, 0.587, 0.114])
    return gray.astype(np.uint8)

def _resize_pil(img: Image.Image, target_max_size: int):
    """
    Resize ảnh sao cho cạnh dài nhất <= target_max_size, giữ nguyên tỉ lệ.
    Nếu ảnh đã nhỏ hơn sẵn thì giữ nguyên.
    """
    if target_max_size is None:
        return img

    w, h = img.size
    max_side = max(w, h)
    if max_side <= target_max_size:
        return img  # không cần resize

    scale = target_max_size / max_side
    new_size = (int(w * scale), int(h * scale))
    return img.resize(new_size, Image.Resampling.LANCZOS)

def read_image_or_csv(uploaded_file, do_resize=False, target_max_size=512):

    name = uploaded_file.name.lower()

    if name.endswith((".png", ".jpg", ".jpeg")):
        img = Image.open(uploaded_file).convert("RGB")

        if do_resize:
            img = _resize_pil(img, target_max_size)

        img_rgb = np.array(img)
        gray = rgb_to_gray(img_rgb)
        return img_rgb, gray

    elif name.endswith(".csv"):
        arr = np.loadtxt(uploaded_file, delimiter=",")
        if arr.max() <= 1.0:
            arr *= 255
        gray = arr.astype(np.uint8)
        img_rgb = np.stack([gray] * 3, axis=-1)
        return img_rgb, gray

    else:
        raise ValueError("Định dạng file không hỗ trợ.")


