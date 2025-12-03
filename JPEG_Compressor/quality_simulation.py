import matplotlib.pyplot as plt
from metrics import compute_rmse, compute_bpp
from jpeg_compressor import compress_with_quality
from utils import load_images  
import os

def simulate_quality_factors(images, quality_factors):
    """
    Simulates compression for different images on multiple quality factors.

    Parameters
    ----------
    images : list
        List of images as numpy arrays.
    quality_factors : list
        List of quality factors to simulate.

    Returns
    -------
    results : dict
        A dictionary with keys as quality factors and values as (RMSE, BPP) tuples.
    """
    results = {i: [] for i in range(len(images))}
    for i, image in enumerate(images):
        print(f"Simulating image {i+1}...")
        for quality in quality_factors:
            compressed_size, compressed_image = compress_with_quality(image, quality)
            rmse = compute_rmse(image, compressed_image)
            bpp = compute_bpp(compressed_size, image.shape)
            results[i].append((rmse, bpp))
    return results

def save_rmse_vs_bpp_with_image(results, images, quality_factors, output_dir="RMSE_BPP_Results"):
    """
    Saves RMSE vs. BPP graphs alongside the corresponding image in a new folder.

    Parameters
    ----------
    results : dict
        A dictionary with keys as images and values as (RMSE, BPP) tuples.
    images : list
        List of images as numpy arrays.
    quality_factors : list
        List of quality factors to simulate.
    output_dir : str, optional
        Directory to save the results. Defaults to "Results".
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for i, (image, values) in enumerate(zip(images, results.values())):
        rmses, bpps = zip(*values)

        # Create a new figure for the combined output
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        # Plot the original image
        axes[0].imshow(image[..., ::-1])  # Convert BGR to RGB for display
        axes[0].set_title(f"Original Image")
        axes[0].axis("off")
        
        # Plot RMSE vs. BPP
        axes[1].plot(bpps, rmses, marker="o")
        for (rmse, bpp, qf) in zip(rmses, bpps, quality_factors):
            axes[1].text(bpp, rmse, str(qf), fontsize=8, ha='right', va='bottom', color="black")
        axes[1].set_xlabel("Bits Per Pixel (BPP)")
        axes[1].set_ylabel("Root Mean Squared Error (RMSE)")
        axes[1].set_title(f"RMSE vs BPP")
        axes[1].grid(True)

        # Save the combined figure
        output_path = os.path.join(output_dir, f"Image_{i}_RMSE_vs_BPP.png")
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close(fig)
        print(f"Saved graph and image for Image {i} at {output_path}")

if __name__ == "__main__":
    images = load_images("Images")
    quality_factors = range(10, 101, 10)  # Simulate quality factors from 10 to 100
    results = simulate_quality_factors(images, quality_factors)
    save_rmse_vs_bpp_with_image(results, images, quality_factors)
