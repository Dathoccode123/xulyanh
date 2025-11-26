import numpy as np

def otsu_manual(gray):
    # hist[i] = p_i = xác suất mức xám i
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    hist /= hist.sum()

    # mG = m_G: trung bình cường độ toàn ảnh
    mG = np.sum(np.arange(256) * hist)

    max_var = 0.0
    best_k = 0

    P1 = 0.0      
    m_k = 0.0   

    for k in range(256):
        P1 += hist[k]
        m_k += k * hist[k]


        if P1 == 0.0 or P1 == 1.0:
            continue

        numerator = (mG * P1 - m_k) ** 2
        denominator = P1 * (1.0 - P1)
        sigma_b2 = numerator / denominator

        if sigma_b2 > max_var:
            max_var = sigma_b2
            best_k = k

    return best_k, max_var


def apply_otsu(gray):
    thr, _ = otsu_manual(gray)
    mask = (gray >= thr).astype(np.uint8) * 255
    return mask, thr
