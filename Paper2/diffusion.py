# diffusion.py
import numpy as np
import scipy.ndimage as ndi
import math
import random
import matplotlib.pyplot as plt
import cv2

class EdgeEnhancingDiffusion:
    def __init__(self, sigma=0.8, lambda_param=0.4):
        """
        Initialize Edge-Enhancing Diffusion parameters
        
        Args:
            sigma (float): Gaussian smoothing parameter
            lambda_param (float): Contrast parameter for diffusivity
        """
        self.sigma = sigma
        self.lambda_param = lambda_param
    
    def gaussian_smoothing(self, image):
        """
        Apply Gaussian smoothing to the image
        
        Args:
            image (np.ndarray): Input image
        
        Returns:
            np.ndarray: Smoothed image
        """
        return ndi.gaussian_filter(image, self.sigma)
    
    def compute_gradient(self, image):
        """
        Compute image gradient
        
        Args:
            image (np.ndarray): Input image
        
        Returns:
            np.ndarray: Gradient magnitude
        """
        gy, gx = np.gradient(image)
        return np.sqrt(gx**2 + gy**2)
    
    def charbonnier_diffusivity(self, gradient):
        """
        Compute Charbonnier diffusivity
        
        Args:
            gradient (np.ndarray): Gradient magnitude
        
        Returns:
            np.ndarray: Diffusivity values
        """
        return 1.0 / np.sqrt(1 + (gradient / self.lambda_param)**2)
    
    def edge_enhancing_diffusion(self, image, boolean_tags, c = 0.1, iterations=250):
        """
        Perform Edge-Enhancing Diffusion with gradient and diffusivity monitoring.
        
        Args:
            image (np.ndarray): Input image.
            boolean_tags (np.ndarray): Boolean mask to control diffusion.
            c (float): Scaling factor for diffusion.
            iterations (int): Number of diffusion iterations.
        
        Returns:
            np.ndarray: Diffused image.
        """
        u = image.copy().astype(float)
        u = u * boolean_tags
        u = u / 255.0

        for i in range(iterations):
            # Smooth gradient computation
            smooth_u = self.gaussian_smoothing(u)

            # Compute gradient
            gradient = self.compute_gradient(smooth_u)
            # print(f"Iteration {i+1}: Gradient Matrix")
            # print(f"Shape: {gradient.shape}, Min: {gradient.min()}, Max: {gradient.max()}, Mean: {gradient.mean()}")

            # Compute diffusivity
            diffusivity = self.charbonnier_diffusivity(gradient)
            # print(f"Iteration {i+1}: Diffusivity Matrix")
            # print(f"Shape: {diffusivity.shape}, Min: {diffusivity.min()}, Max: {diffusivity.max()}, Mean: {diffusivity.mean()}")
            
            # Compute diffusion
            laplacian = ndi.laplace(u)
            # u += c * laplacian * (1 - boolean_tags)
            u += diffusivity * c * laplacian * (1 - boolean_tags)

            if i == iterations // 2:
                self.lambda_param /= 1
        
        self.lambda_param *= 1
        return u * 255.0
    
    def interpolation_swapper(self, reconstruced_image, boolean_tags, c = 0.1, iterations=300):
        u = reconstruced_image.copy().astype(float)
        boolean_tags = 1 - boolean_tags

        u = u / 255.0
        for i in range(iterations):
            # Smooth gradient computation
            smooth_u = self.gaussian_smoothing(u)

            # Compute gradient
            gradient = self.compute_gradient(smooth_u)
            # print(f"Iteration {i+1}: Gradient Matrix")
            # print(f"Shape: {gradient.shape}, Min: {gradient.min()}, Max: {gradient.max()}, Mean: {gradient.mean()}")

            # Compute diffusivity
            diffusivity = self.charbonnier_diffusivity(gradient)
            # print(f"Iteration {i+1}: Diffusivity Matrix")
            # print(f"Shape: {diffusivity.shape}, Min: {diffusivity.min()}, Max: {diffusivity.max()}, Mean: {diffusivity.mean()}")
            
            # Compute diffusion
            laplacian = ndi.laplace(u)
            # u += c * laplacian * (1 - boolean_tags)
            u += diffusivity * c * laplacian * (1 - boolean_tags)

            if i == iterations // 2:
                self.lambda_param /= 1
        
        self.lambda_param *= 1
        return u * 255.0

    def lack_computer(self, image, boolean_matrix):
        """
        Computes the average MSE for pixels in the image where the boolean matrix is 1,
        and all valid eight neighbors in the boolean matrix are 0.
        
        Parameters
        ----------
        image : np.ndarray
            A 2D numpy array representing the image.
        boolean_matrix : np.ndarray
            A 2D numpy array of the same shape as `image`, with 1 indicating the pixels to consider.
        
        Returns
        -------
        float
            The average MSE for the valid pixels.
        """
        # Ensure image and boolean_matrix have the same dimensions
        assert image.shape == boolean_matrix.shape, "Image and boolean_matrix must have the same shape."
        
        rows, cols = image.shape
        total_mse = 0
        count = 0

        # Directions for 8 neighbors: (row_offset, col_offset)
        neighbors = [(-1, 0), (0, -1), (0, 1), (1, 0)]

        for r in range(rows):  # Iterate through all rows
            for c in range(cols):  # Iterate through all columns
                if boolean_matrix[r, c] == 1:
                    # Collect valid neighbors
                    valid_neighbors = []
                    for dr, dc in neighbors:
                        nr, nc = r + dr, c + dc  # Neighbor's row and column
                        if 0 <= nr < rows and 0 <= nc < cols:  # Check bounds
                            if boolean_matrix[nr, nc] == 0:  # Neighbor must be 0 in boolean_matrix
                                valid_neighbors.append(image[nr, nc])
                            else:
                                valid_neighbors = []
                                break
                    # Compute MSE if there are valid neighbors
                    if valid_neighbors:
                        mse = np.mean((np.array(valid_neighbors) - image[r, c]) ** 2)
                        total_mse += mse
                        count += 1

        # Return the average MSE or 0 if no valid pixels
        return total_mse / count if count > 0 else 0.0
    
    def point_optimizer(self, image, reconstructed_image, boolean_matrix):
        """
        Optimizes the pixel values in the reconstructed image based on the condition
        that the corresponding pixel in the boolean matrix is 1 and all existing neighbors are 0.
        For such pixels, it updates the pixel value by multiplying it with:
        (1 + (sqrt(MSE of neighbors) / current pixel value)).
        
        Parameters
        ----------
        image : np.ndarray
            Original image as a 2D numpy array.
        reconstructed_image : np.ndarray
            Reconstructed image as a 2D numpy array (values to be updated).
        boolean_matrix : np.ndarray
            A 2D numpy array with 1 indicating the pixels to consider for optimization.
            
        Returns
        -------
        np.ndarray
            Updated reconstructed image.
        """
        assert image.shape == reconstructed_image.shape == boolean_matrix.shape, \
            "All input arrays must have the same shape."
        
        rows, cols = image.shape
        updated_reconstruced_image = reconstructed_image.copy().astype(float)
        # Directions for 8 neighbors: (row_offset, col_offset)
        neighbors = [(-1, -1), (-1, 0), (-1, 1), 
                    (0, -1),  (0,0),  (0, 1), 
                    (1, -1), (1, 0), (1, 1)]

        # Iterate through all pixels
        for r in range(rows):
            for c in range(cols):
                if boolean_matrix[r, c] == 1:
                    # Collect valid neighbors
                    valid_neighbors = []
                    for dr, dc in neighbors:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols:  # Check bounds
                            # if boolean_matrix[nr, nc] == 0:# Neighbor must be 0 in boolean_matrix
                            valid_neighbors.append(image[nr, nc] - reconstructed_image[nr, nc])
                    
                    error = np.sum(valid_neighbors)/len(valid_neighbors)
                    if math.isnan(error):
                        print("error is NaN ", len(valid_neighbors))
                    # print(np.sum(valid_neighbors), len(valid_neighbors))
                    updated_reconstruced_image[r,c] += error
                    # Proceed if valid neighbors exist

        return updated_reconstruced_image

    def quality_tester(self):
        """
        Updated quality tester function to set a fraction of points in the image to `x`,
        apply edge-enhancing diffusion, and save the resulting image.
        """
        n = 201  # Size of the image (must be odd)
        x = 100  # Value to set for selected points
        y = 0  # Default value for the rest of the points
        fraction_of_points = 0.5  # Fraction of points to set to x
        assert n % 2 == 1, "The size of the image (n) must be odd."

        # Generate the n x n image
        image = np.full((n, n), y, dtype=float)

        # Select random points to set to x
        num_points = max(1, int(fraction_of_points * n * n))
        points = random.sample([(i, j) for i in range(n) for j in range(n)], num_points)
        for i, j in points:
            # image[i, j] = x if random.random() < 0.5 else x + 20
            image[i,j] = x if 2 * j > n else x + 20
        # Create the boolean matrix
        boolean_matrix = np.zeros((n, n), dtype=int)
        for i, j in points:
            boolean_matrix[i, j] = 1

        # Perform edge-enhancing diffusion
        iterations = 1000
        c = 0.1
        reconstructed_image = self.edge_enhancing_diffusion(image, boolean_matrix, c, iterations)
        cv2.imwrite('special.png', reconstructed_image.astype(np.uint8))
        # Save the reconstructed image
        plt.imshow(reconstructed_image, cmap='gray')
        plt.colorbar()
        plt.title("Reconstructed Image")
        plt.savefig("special_image.png")
        plt.close()

        # Display the matrices
        print("Original Image:")
        print(image)
        print("\nBoolean Matrix:")
        print(boolean_matrix)
        print("\nReconstructed Image (after edge-enhancing diffusion):")
        np.set_printoptions(suppress=True, formatter={'float': '{:0.2f}'.format})
        print(reconstructed_image)

if __name__ == "__main__":
    processor = EdgeEnhancingDiffusion(sigma=0.8, lambda_param=0.4)
    processor.quality_tester()
