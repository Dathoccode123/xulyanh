import numpy as np

def kmeans_manual(img_rgb, K=3, max_iter=20):
    """
    Phân cụm ảnh màu RGB bằng K-means.

    Input:
        img_rgb : ảnh màu dạng numpy array (H, W, 3), dtype uint8
        K       : số cụm màu
        max_iter: số vòng lặp tối đa

    Output:
        segmented_pixels : ảnh sau phân cụm (H, W, 3), mỗi pixel mang màu centroid
        labels_img       : ma trận nhãn cụm (H, W), mỗi phần tử trong [0..K-1]
    """


    pixels = img_rgb.reshape(-1, 3).astype(np.float32)
    N = pixels.shape[0]  


    rng = np.random.default_rng()
    init_indices = rng.choice(N, K, replace=False)
    centroids = pixels[init_indices].copy()  # shape (K, 3)

  
    for _ in range(max_iter):

        diff = pixels[:, None, :] - centroids[None, :, :]

        # distances_sq[i, k] = ||pixels[i] - centroids[k]||^2
        # = (ΔR)^2 + (ΔG)^2 + (ΔB)^2
        # shape: (N, K)
        distances_sq = np.sum(diff ** 2, axis=2)


        labels = np.argmin(distances_sq, axis=1)  



        new_centroids = np.zeros_like(centroids)

        for k in range(K):

            cluster_pixels = pixels[labels == k] 

            if cluster_pixels.size > 0:

                new_centroids[k] = cluster_pixels.mean(axis=0)
            else:

                rand_idx = rng.integers(0, N)
                new_centroids[k] = pixels[rand_idx]


        if np.allclose(new_centroids, centroids):
            centroids = new_centroids
            break

        centroids = new_centroids

    segmented_pixels = centroids[labels].reshape(img_rgb.shape).astype(np.uint8)


    labels_img = labels.reshape(img_rgb.shape[:2])

    return segmented_pixels, labels_img


