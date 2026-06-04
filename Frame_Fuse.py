import cv2
import numpy as np
import os
import glob

def image_entropy(gray_img):
    """Compute the information entropy of a grayscale image (bits per pixel)."""
    hist = cv2.calcHist([gray_img], [0], None, [256], [0, 256])
    hist = hist.flatten() / hist.sum()
    hist = hist[hist > 0]
    entropy = -np.sum(hist * np.log2(hist))
    return entropy

def compute_sharpness_map(gray_img, method='laplacian_variance'):
    """
    Compute a sharpness map (per-pixel sharpness score) for a grayscale image.
    
    Supported methods:
        'laplacian_variance'  - Absolute response of a 3x3 Laplacian kernel.
        'improved_laplacian'  - Sum of absolute responses from custom 1x5 horizontal
                                and 5x1 vertical kernels: [-1, 0, 2, 0, -1].
    """
    if method == 'laplacian_variance':
        # Standard 3x3 Laplacian kernel
        laplacian = cv2.Laplacian(gray_img, cv2.CV_32F)
        sharpness = np.abs(laplacian)
    elif method == 'improved_laplacian':
        # Custom 1x5 horizontal and 5x1 vertical kernels
        kh = np.array([[-1, 0, 2, 0, -1]], dtype=np.float32)
        kv = kh.T
        lap_h = cv2.filter2D(gray_img.astype(np.float32), cv2.CV_32F, kh)
        lap_v = cv2.filter2D(gray_img.astype(np.float32), cv2.CV_32F, kv)
        sharpness = np.abs(lap_h) + np.abs(lap_v)
    else:
        raise ValueError("Unknown method")
    return sharpness

def fuse_all_in_focus(images, method='laplacian_variance'):
    """
    Multi-frame fusion using the "all-in-focus" strategy.
    
    For each pixel position, the pixel from the frame with the highest
    local sharpness is selected.
    
    Args:
        images: List of BGR images (all must have the same dimensions).
        method: Sharpness computation method (see compute_sharpness_map).
    
    Returns:
        Fused BGR image.
    """
    if not images:
        return None
    # Convert to grayscale and compute sharpness maps
    gray_images = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in images]
    sharpness_maps = [compute_sharpness_map(gray, method) for gray in gray_images]
    
    # Stack sharpness maps to find the best source frame per pixel
    sharpness_stack = np.stack(sharpness_maps, axis=2)  # H x W x N
    best_idx = np.argmax(sharpness_stack, axis=2)      # H x W
    
    # Assemble the fused image using the best indices
    h, w = images[0].shape[:2]
    fused = np.zeros_like(images[0], dtype=np.uint8)
    for i in range(len(images)):
        mask = (best_idx == i)
        fused[mask] = images[i][mask]
    return fused

def main():
    # ========== Configuration ==========
    input_folder = "./frames_output"          # Folder containing input frames
    output_image = "fused_result.jpg"         # Path for the fused output
    method = 'improved_laplacian'             # 'laplacian_variance' or 'improved_laplacian'
    # ====================================
    
    # Read all images (sorted by filename; order does not affect fusion)
    img_paths = sorted(glob.glob(os.path.join(input_folder, "*.jpg")))
    if not img_paths:
        print("No images found. Please check the folder path.")
        return
    
    images = []
    print(f"Found {len(img_paths)} images")
    for path in img_paths:
        img = cv2.imread(path)
        if img is None:
            print(f"Warning: Cannot read {path}")
            continue
        images.append(img)
    
    if not images:
        return
    
    # 1. Compute information entropy for each input image
    entropies = []
    for idx, img in enumerate(images):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ent = image_entropy(gray)
        entropies.append(ent)
        print(f"Image {idx+1}: {os.path.basename(img_paths[idx])} entropy = {ent:.4f} bits/pixel")
    
    # 2. Multi-frame fusion for extended depth of field
    print("\nFusing images to create all-in-focus result...")
    fused = fuse_all_in_focus(images, method=method)
    if fused is None:
        print("Fusion failed.")
        return
    
    # 3. Compute entropy of the fused image
    fused_gray = cv2.cvtColor(fused, cv2.COLOR_BGR2GRAY)
    fused_entropy = image_entropy(fused_gray)
    print(f"\nFused image entropy = {fused_entropy:.4f} bits/pixel")
    
    # Optional: Compute percentage entropy improvement
    avg_entropy = np.mean(entropies)
    improvement = (fused_entropy - avg_entropy) / avg_entropy * 100
    print(f"Average source entropy = {avg_entropy:.4f}")
    print(f"Entropy improvement = {improvement:.2f}%")
    
    # Save the fused image
    cv2.imwrite(output_image, fused)
    print(f"\nFused image saved as: {output_image}")
    
    # Optional: Display the result
    cv2.imshow("Fused Image", fused)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()