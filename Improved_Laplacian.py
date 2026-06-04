import cv2
import numpy as np
import sys

def compute_sharpness_heatmap(image, scale=0.25):
    """
    Generate a sharpness heatmap using a custom Laplacian kernel.
    
    The kernel is defined as:
        Horizontal: [-1, 0, 2, 0, -1]
        Vertical:   transpose of the horizontal kernel.
    
    Steps:
        1. Downsample the image by the given scale factor.
        2. Convert to grayscale.
        3. Convolve with the horizontal and vertical kernels separately.
        4. Combine the absolute responses to obtain a sharpness measure.
        5. Smooth the result with a 3x3 box filter.
        6. Normalize the map to the range [0, 255].
        7. Apply the JET colormap.
        8. Upsample back to the original resolution.
    
    Args:
        image: Input image (BGR format, as read by OpenCV).
        scale: Downsampling factor (default 0.25).
    
    Returns:
        heatmap_full: Colored heatmap (BGR) at original image size.
        heatmap_norm: Grayscale normalized sharpness map (uint8).
    """
    h, w = image.shape[:2]
    # Downsample for efficiency
    small = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Horizontal and vertical Laplacian-like kernels
    kh = np.array([[-1, 0, 2, 0, -1]], dtype=np.float32)
    kv = kh.T  # 5x1 vertical kernel

    # Apply both kernels and sum absolute responses
    lap_h = cv2.filter2D(gray, cv2.CV_32F, kh)
    lap_v = cv2.filter2D(gray, cv2.CV_32F, kv)
    laplacian = np.abs(lap_h) + np.abs(lap_v)

    # Local averaging to reduce noise
    heatmap_raw = cv2.boxFilter(laplacian, ddepth=-1, ksize=(3, 3))

    # Normalize to 0-255 range
    heatmap_norm = cv2.normalize(heatmap_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Apply JET colormap for visualization
    heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

    # Restore original resolution
    heatmap_full = cv2.resize(heatmap_color, (w, h), interpolation=cv2.INTER_LINEAR)

    return heatmap_full, heatmap_norm

def main():
    if len(sys.argv) != 2:
        print("Usage: python heatmap.py <image_path>")
        print("Example: python heatmap.py sample.jpg")
        return

    img_path = sys.argv[1]
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Cannot read image from {img_path}")
        return

    heatmap, _ = compute_sharpness_heatmap(img)
    overlay = cv2.addWeighted(img, 0.5, heatmap, 0.5, 0)

    # Save the three output images
    base_name = img_path.rsplit('.', 1)[0]
    cv2.imwrite(f"{base_name}_original_IL.png", img)
    cv2.imwrite(f"{base_name}_heatmap_IL.png", heatmap)
    cv2.imwrite(f"{base_name}_overlay_IL.png", overlay)
    print(f"Saved: {base_name}_original_IL.png, {base_name}_heatmap_IL.png, {base_name}_overlay_IL.png")

    # Optional display windows
    cv2.imshow("Original Image", img)
    cv2.imshow("Sharpness Heatmap (Blue=Blurry, Red=Sharp)", heatmap)
    cv2.imshow("Overlay (50% transparency)", overlay)
    print("Test Complete")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
