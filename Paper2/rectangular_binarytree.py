import numpy as np
import cv2
import scipy.ndimage as ndi
import matplotlib.pyplot as plt
from diffusion import EdgeEnhancingDiffusion

def prune_boolean_matrix(matrix):
    """
    Prunes a boolean matrix by erasing 1s if the four neighbors (top, bottom, left, right)
    are also 1s. The process is done from top to bottom, left to right, and updates are
    only compared with the updated values.

    Args:
        matrix (np.ndarray): Input boolean matrix.
    
    Returns:
        np.ndarray: The pruned boolean matrix.
    """
    rows, cols = matrix.shape
    
    # Create a copy of the matrix to keep track of the updated values
    updated_matrix = matrix.copy()
    
    for i in range(rows):
        for j in range(cols):
            # Check if current element is 1 and if all four neighbors are also 1
            if updated_matrix[i, j] == 1:
                # Check top, bottom, left, and right neighbors (avoid out of bounds)
                top = updated_matrix[i-1, j] if i > 0 else 0
                bottom = updated_matrix[i+1, j] if i < rows - 1 else 0
                left = updated_matrix[i, j-1] if j > 0 else 0
                right = updated_matrix[i, j+1] if j < cols - 1 else 0

                # If all neighbors are 1, set the current element to 0 in the updated matrix
                if top == 1 and bottom == 1 and left == 1 and right == 1:
                    updated_matrix[i, j] = 0

    return updated_matrix

class TreeNode:
    def __init__(self, is_divided, pixels=None):
        """
        Initialize a binary tree node for representing subimages.
        
        Args:
            is_divided (bool): True if the subimage is divided further, False otherwise.
            pixels (tuple): Pixel values stored at this node.
        """
        self.is_divided = is_divided
        self.pixels = pixels
        self.left = None  # Left child
        self.right = None  # Right child


class RecursiveImageCompression:
    def __init__(self, image, a, l, sigma=0.8, lambda_param=0.4, c=0.2, max_depth=25):
        """
        Initialize the recursive compression parameters and set up diffusion
        
        Args:
            image (np.ndarray): The input image to be compressed
            a (float): Parameter for splitting threshold
            l (float): Parameter for splitting threshold
            sigma (float): Gaussian smoothing parameter
            lambda_param (float): Contrast parameter for diffusivity
            c (float): Scaling factor for diffusion
            max_depth (int): Maximum depth of recursion
        """
        self.image = image
        self.a = a
        self.l = l
        self.sigma = sigma
        self.lambda_param = lambda_param
        self.c = c
        self.max_depth = max_depth #Technically not using as of now. 
        self.diffusion = EdgeEnhancingDiffusion(sigma=sigma, lambda_param=lambda_param)
        self.binary_tree_root = None  # Root node of the binary tree
        self.pixels_list = []  # List of pixel values
        self.structure_sequence = []  # Sequence of '(' and ')'
        
        # Initialize the subimages list with the original image
        # self.subimages = [(image, 0, 0, image.shape[0], image.shape[1], 0)]  # (image, start_row, start_col, end_row, end_col, depth)
        
    def mse(self, image1, image2):
        """
        Compute Mean Squared Error (MSE) between two images
        
        Args:
            image1 (np.ndarray): First image
            image2 (np.ndarray): Second image
        
        Returns:
            float: MSE value
        """
        return np.mean((image1 - image2) ** 2)
    
    def recursive_split(self):
        """
        Perform recursive compression and splitting of subimages
        
        Returns:
            np.ndarray: Final boolean mask indicating which pixels should be stored
        """
        boolean_tag = np.zeros(self.image.shape, dtype=bool)

        boolean_tag[0, 0] = True
        boolean_tag[0, self.image.shape[1] - 1] = True
        boolean_tag[0, (self.image.shape[1] - 1)//2] = True
        boolean_tag[(self.image.shape[0] - 1)//2, 0] = True
        boolean_tag[(self.image.shape[0] - 1)//2, self.image.shape[1] - 1] = True
        boolean_tag[self.image.shape[0] - 1, 0] = True
        boolean_tag[self.image.shape[0] - 1, self.image.shape[1] - 1] = True
        boolean_tag[self.image.shape[0] - 1, (self.image.shape[1] - 1)//2] = True

        self.pixels_list.append((self.image[0, 0], 0, 0))
        self.pixels_list.append((self.image[0, self.image.shape[1] - 1], 0, self.image.shape[1] - 1))
        self.pixels_list.append((self.image[0, (self.image.shape[1] - 1) // 2], 0, (self.image.shape[1] - 1) // 2))
        self.pixels_list.append((self.image[(self.image.shape[0] - 1) // 2, 0], (self.image.shape[0] - 1) // 2, 0))
        self.pixels_list.append((self.image[(self.image.shape[0] - 1) // 2, self.image.shape[1] - 1], (self.image.shape[0] - 1) // 2, self.image.shape[1] - 1))
        self.pixels_list.append((self.image[self.image.shape[0] - 1, 0], self.image.shape[0] - 1, 0))
        self.pixels_list.append((self.image[self.image.shape[0] - 1, self.image.shape[1] - 1], self.image.shape[0] - 1, self.image.shape[1] - 1))
        self.pixels_list.append((self.image[self.image.shape[0] - 1, (self.image.shape[1] - 1) // 2], self.image.shape[0] - 1, (self.image.shape[1] - 1) // 2))

        self.binary_tree_root = TreeNode(is_divided=True)  # Root node
        nodes_stack = [self.binary_tree_root]  # Stack to manage tree nodes for subimages

        
        # Initialize the subimages list with the full image area
        max_depth_realized = 0
        subimages = [(0, 0, self.image.shape[0] - 1, self.image.shape[1] - 1, 0)]  # (start_row, start_col, end_row, end_col, depth)
        
        # While there are subimages to process
        counter = 0
        while len(subimages) > 0:
            # print("Subimages Len ", len(subimages))
            # print("Number of subimages ", len(subimages))
            # Get the first subimage from the list
            new_subimages = []  # List to store new subimages for the next iteration

            # Perform initial diffusion and get the reconstructed image
            reconstructed_image = self.diffusion.edge_enhancing_diffusion(self.image, boolean_tag)
            counter = counter + 1
            # print(counter)
            countdown = 100
            # print("Algo called ", counter)
            for idx, (start_row, start_col, end_row, end_col, depth) in enumerate(subimages):
                countdown -= 1
                if(countdown == 0):
                    reconstructed_image = self.diffusion.edge_enhancing_diffusion(self.image, boolean_tag)
                    counter += 1
                    # print(counter)
                    countdown = 100
                
                current_node = nodes_stack.pop(0)  # Get the current node
                      
                # Create the boolean mask for the current subimage
                current_boolean_tag = np.zeros(self.image.shape, dtype=bool)
                current_boolean_tag[start_row:end_row, start_col:end_col] = True
                
                # Compute MSE between original and reconstructed image, only for the current subimage
                # reconstructed_image_mine = self.diffusion.edge_enhancing_diffusion(self.image[start_row:end_row + 1, start_col:end_col + 1], boolean_tag[start_row:end_row + 1, start_col:end_col + 1])
                mse_value = self.mse(self.image[start_row:end_row + 1, start_col:end_col + 1], reconstructed_image[start_row:end_row + 1, start_col:end_col + 1])
                # mse_value = self.mse(self.image[start_row:end_row + 1, start_col:end_col + 1], reconstructed_image_mine)
                # Check if splitting is needed based on the threshold

                if mse_value > self.a * (self.l ** depth):
                    if (end_row - start_row) + 1 <= 2 and (end_col - start_col) + 1 <= 2:
                        # boolean_tag[start_row:end_row, start_col:end_col] = True
                        if boolean_tag[start_row, start_col] != True:
                            boolean_tag[start_row, start_col] = True
                            pixels = tuple(self.image[start_row, start_col].flatten())
                            current_node.is_divided = True
                            current_node.pixels = pixels
                            self.pixels_list.append((self.image[start_row, start_col], start_row, start_col))
                        
                        self.structure_sequence.append('(')
                        continue

                    # print(mse_value)
                    # if mse_value > 100/(255**2):
                    # If splitting is required, divide the subimage into two
                    if (end_row - start_row) < (end_col - start_col):  # Split vertically (along middle column)
                        mid_col = (start_col + end_col) // 2
                        new_subimage1 = (start_row, start_col, end_row, mid_col, depth + 1)
                        new_subimage2 = (start_row, mid_col, end_row, end_col, depth + 1)
                        
                        left_child = TreeNode(is_divided=True)
                        right_child = TreeNode(is_divided=True)
                        current_node.left = left_child
                        current_node.right = right_child
                        
                        
          
                        # Mark the middle column for storing
                        mid_point = (start_row + end_row) // 2
                        
                        if boolean_tag[start_row, mid_col] != True:
                            boolean_tag[start_row, mid_col] = True
                            self.pixels_list.append((self.image[start_row, mid_col], start_row, mid_col))

                        if boolean_tag[mid_point, mid_col] != True:
                            boolean_tag[mid_point, mid_col] = True
                            self.pixels_list.append((self.image[mid_point, mid_col], mid_point, mid_col))

                        if boolean_tag[end_row, mid_col] != True:
                            boolean_tag[end_row, mid_col] = True
                            self.pixels_list.append((self.image[end_row, mid_col], end_row, mid_col))
                        
                        # current_node.pixels = (self.image[start_row, mid_col],
                        #                        self.image[mid_point, mid_col],
                        #                        self.image[end_row, mid_col])
                        
                        # self.pixels_list.extend(current_node.pixels)
                        self.structure_sequence.append('(')
          
                        # Add the new subimages to the list

                        if new_subimage1[4] <= self.max_depth:
                            new_subimages.append(new_subimage1)
                            nodes_stack.append(left_child)
                            depth = new_subimage1[4]
                            if(depth > max_depth_realized):
                                max_depth_realized = depth
                        else:
                            left_child.is_divided = False
                        if new_subimage2[4] <= self.max_depth:
                            new_subimages.append(new_subimage2)
                            nodes_stack.append(right_child)
                            depth = new_subimage2[4]
                            if(depth > max_depth_realized):
                                max_depth_realized = depth
                        else:
                            left_child.is_divided = False

                    else:  # Split horizontally (along middle row)
                        mid_row = (start_row + end_row) // 2
                        new_subimage1 = (start_row, start_col, mid_row, end_col, depth + 1)
                        new_subimage2 = (mid_row, start_col, end_row, end_col, depth + 1)
                        
                        # Mark the middle row for storing
                        left_child = TreeNode(is_divided=True)
                        right_child = TreeNode(is_divided=True)
                        current_node.left = left_child
                        current_node.right = right_child
                        
                        

                        
                        if boolean_tag[mid_row, start_col] != True:
                            boolean_tag[mid_row, start_col] = True
                            self.pixels_list.append((self.image[mid_row, start_col], mid_row, start_col))

                        mid_point = (start_col + end_col) // 2
                        if boolean_tag[mid_row, mid_point] != True:
                            boolean_tag[mid_row, mid_point] = True
                            self.pixels_list.append((self.image[mid_row, mid_point], mid_row, mid_point))

                        if boolean_tag[mid_row, end_col] != True:
                            boolean_tag[mid_row, end_col] = True
                            self.pixels_list.append((self.image[mid_row, end_col], mid_row, end_col))
                        
                        # current_node.pixels = (self.image[mid_row, start_col],
                        #                        self.image[mid_row, mid_point],
                        #                        self.image[mid_row, end_col])
                        # self.pixels_list.extend(current_node.pixels)
                        self.structure_sequence.append('(')

                        # Add the new subimages to the list
                        if new_subimage1[4] <= self.max_depth:
                            new_subimages.append(new_subimage1)
                            nodes_stack.append(left_child)
                            depth = new_subimage1[4]
                            if(depth > max_depth_realized):
                                max_depth_realized = depth
                        else:
                            left_child.is_divided = False
                        if new_subimage2[4] <= self.max_depth:
                            new_subimages.append(new_subimage2)
                            nodes_stack.append(right_child)
                            depth = new_subimage2[4]
                            if(depth > max_depth_realized):
                                max_depth_realized = depth
                        else:
                            left_child.is_divided = False

                else:
                    # No splitting required, add this subimage's boolean tag to the final result
                    # print("Removed\n")
                    current_node.is_divided = False
                    self.structure_sequence.append(')') 
                    pass
            # After processing all subimages, update subimages for the next iteration
            subimages = new_subimages
        
        # print("Max Depth Realized ", max_depth_realized)
        # print("Fraction ", np.sum(boolean_tag)/(self.image.shape[0] * self.image.shape[1]))
        # # Save the boolean tag as an image (for visualization)
        # plt.imshow(boolean_tag, cmap='gray')
        # plt.title("Boolean Tag Visualization")
        # plt.colorbar(label='Stored Pixels')
        # plt.savefig("test1_mask.png")
        # plt.show()

        # print("Boolean tag saved as 'test1_mask.png'")
        # print("Copying factor ", len(self.pixels_list)/np.sum(boolean_tag))
        # reconstructed_image = self.diffusion.edge_enhancing_diffusion(self.image, boolean_tag, iterations=1000)
        # print("Lack ", self.diffusion.lack_computer(reconstructed_image.astype(np.uint8), boolean_tag))
        # print("Actual Lack in Image ", self.diffusion.lack_computer(self.image, boolean_tag))
        # print("But MSE ", np.mean((reconstructed_image.astype(np.uint8) - self.image) ** 2))

        # updated_image = self.diffusion.point_optimizer(self.image, reconstructed_image, boolean_tag)
        # reconstructed_image = self.diffusion.edge_enhancing_diffusion(updated_image, boolean_tag, iterations=1000)
        # print("But MSE with better reconstruction ", np.mean((reconstructed_image - self.image) ** 2))
        # plt.imshow(reconstructed_image, cmap='gray')
        # plt.title("Reconstructed Image")
        # plt.colorbar(label='Pixel Intensity')
        # plt.show()

        # self.diffusion.quality_tester()

        object_image, best_lambda = self.diffusivity_optimizer(self.image, boolean_tag)
        
        object_image = (object_image).astype(np.uint8)  # Ensure 8-bit range (0-255)

        # print("But MSE after just computing object_image", np.mean((object_image - self.image) ** 2))

        # object_image = self.diffusion.edge_enhancing_diffusion(object_image, boolean_tag, iterations=1000)
        # print("But MSE finally ", np.mean((object_image.astype(np.uint8) - self.image) ** 2))

        def pixel_list_modifier(object_image, pixels_list):
            final_list = []
            for pixel in pixels_list:
                final_list.append(object_image[pixel[1], pixel[2]])
            return final_list

        self.pixels_list = pixel_list_modifier(object_image, self.pixels_list)
        self.pixels_list = np.floor(self.pixels_list).astype(np.uint8)
        # test_image = cv2.imread('test1.jpg', cv2.IMREAD_GRAYSCALE)

        # object_image = EdgeEnhancingDiffusion(sigma=self.sigma, lambda_param=best_lambda).edge_enhancing_diffusion(object_image, boolean_tag, c=self.c, iterations=200)
        # object_image = EdgeEnhancingDiffusion(self.sigma, lambda_param=best_lambda).point_optimizer(self.image, object_image, boolean_tag)
        object_image_uint = (object_image).astype(np.uint8)  # Ensure 8-bit range (0-255)
        cv2.imwrite('object_image_tmp.png', object_image_uint)

        obj = cv2.imread('object_image_tmp.png', cv2.IMREAD_GRAYSCALE)
        # print("Final MSE from compressor side ", np.mean((obj - test_image) ** 2))
        return boolean_tag, self.structure_sequence, self.pixels_list, best_lambda

    def diffusivity_optimizer(self, image, boolean_matrix):

        # List of lambdas to be tried
        candidate_lambdas = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

        object_image = self.diffusion.edge_enhancing_diffusion(image, boolean_matrix, iterations=200)
        
        threshold = 3
        best_mse = 2 * np.mean(image ** 2)
        last_mse = best_mse + 2 * threshold

        def lambda_optimizer():
            best_lambda = candidate_lambdas[0]
            best_lambda_mse = 2 * np.mean(image ** 2)
            for lambda_param in candidate_lambdas:
                reconstructed_image = EdgeEnhancingDiffusion(self.sigma, lambda_param=lambda_param).edge_enhancing_diffusion(object_image, boolean_matrix, c = self.c, iterations = 200)
                this_lambda_mse = np.mean((reconstructed_image.astype(np.uint8) - image)**2)
                # print("this ", this_lambda_mse)
                if(this_lambda_mse < best_lambda_mse):
                    best_lambda_mse = this_lambda_mse
                    best_lambda = lambda_param
            
            return best_lambda
        
        counter = 0
        last_updater=object_image
        last_lambda=0.8
        while abs(last_mse - best_mse) > threshold:
            if counter == 10:
                break
            if(last_mse < best_mse):
                best_mse = last_mse
            
            best_lambda = lambda_optimizer()
            # print("best lambda ", best_lambda)
            last_updater=object_image
            last_lambda=best_lambda
            object_image = EdgeEnhancingDiffusion(self.sigma, lambda_param=best_lambda).edge_enhancing_diffusion(object_image, boolean_matrix, c = self.c, iterations = 200)
            object_image = EdgeEnhancingDiffusion(self.sigma, lambda_param=best_lambda).point_optimizer(image, object_image, boolean_matrix)
            last_mse = np.mean((object_image.astype(np.uint8) - image)**2)
            # point_object = EdgeEnhancingDiffusion(self.sigma, lambda_param=best_lambda).point_optimizer(image, object_image, boolean_matrix)
            # last_mse = np.mean((point_object - image)**2)
            # if(np.mean((object_image - image) ** 2) < last_mse):
            #     break
            # else:
            #     object_image = point_object
            # print("last mse ", last_mse)
            counter += 1
        best_lambda = lambda_optimizer()

        return object_image, best_lambda

        


    def reconstruct_boolean_tag(self, structure_sequence, pixels_list, image_size):
        """
        Reconstruct the boolean tag and an image with stored pixel values.

        Args:
            structure_sequence (list): Sequence of '(' and ')' representing the structure.
            pixels_list (list): List of pixel values corresponding to the stored pixels.
            image_size (tuple): Dimensions of the image (rows, cols).

        Returns:
            np.ndarray: Reconstructed boolean tag.
            np.ndarray: Image with pixel values filled at stored positions.
        """
        boolean_tag = np.zeros(image_size, dtype=bool)
        reconstructed_image = np.zeros(image_size, dtype=np.float32)
        subimages = [(0, 0, image_size[0] - 1, image_size[1] - 1, 0)]  # Stack for managing subimages
        pixel_idx = 0
        sequence_idx = 0

        # Assuming reconstructed_image and reconstructed_boolean_tag are already initialized
        positions = [
            (0, 0),
            (0, image_size[1] - 1),
            (0, (image_size[1] - 1) // 2),
            ((image_size[0] - 1) // 2, 0),
            ((image_size[0] - 1) // 2, image_size[1] - 1),
            (image_size[0] - 1, 0),
            (image_size[0] - 1, image_size[1] - 1),
            (image_size[0] - 1, (image_size[1] - 1) // 2)
        ]

        # Assuming pixels_list contains the corresponding values
        for idx, (row, col) in enumerate(positions):
            reconstructed_image[row, col] = pixels_list[idx]  # Restore pixel value
            boolean_tag[row, col] = True        # Mark boolean tag as true

        # Move pixel_idx to skip these values
        pixel_idx += len(positions)  # Increment by 8

        while len(subimages) > 0:
            new_subimages = []

            for idx, (start_row, start_col, end_row, end_col, depth) in enumerate(subimages):
                symbol = structure_sequence[sequence_idx]
                sequence_idx += 1

                if symbol == '(':
                    if end_row - start_row <= 1 and end_col - start_col <= 1:
                        # Small subimage: store all pixels in the region
                        if boolean_tag[start_row, start_col] != True:
                            boolean_tag[start_row, start_col] = True
                            for i in range(start_row, start_row + 1):
                                for j in range(start_col, start_col + 1):
                                    reconstructed_image[i, j] = pixels_list[pixel_idx]
                                    pixel_idx += 1
                    
                    elif (end_row - start_row) < (end_col - start_col):  # Vertical split
                        mid_col = (start_col + end_col) // 2
                        new_subimage1 = (start_row, start_col, end_row, mid_col, depth + 1)
                        new_subimage2 = (start_row, mid_col, end_row, end_col, depth + 1)

                        # Mark the middle column for storing
                        if boolean_tag[start_row, mid_col] != True:
                            boolean_tag[start_row, mid_col] = True
                            reconstructed_image[start_row, mid_col] = pixels_list[pixel_idx]
                            pixel_idx += 1
                    
                        mid_point = (start_row + end_row) // 2
                        if boolean_tag[mid_point, mid_col] != True:
                            boolean_tag[mid_point, mid_col] = True
                            reconstructed_image[mid_point, mid_col] = pixels_list[pixel_idx]
                            pixel_idx += 1

                        if boolean_tag[end_row, mid_col] != True:
                            boolean_tag[end_row, mid_col] = True
                            reconstructed_image[end_row, mid_col] = pixels_list[pixel_idx]
                            pixel_idx += 1
          
                        # Add the new subimages to the list

                        if new_subimage1[4] <= self.max_depth:
                            new_subimages.append(new_subimage1)
                            depth = new_subimage1[4]
                        if new_subimage2[4] <= self.max_depth:
                            new_subimages.append(new_subimage2)
                            depth = new_subimage2[4]

                    else:  # Horizontal split
                        mid_row = (start_row + end_row) // 2
                        new_subimage1 = (start_row, start_col, mid_row, end_col, depth + 1)
                        new_subimage2 = (mid_row, start_col, end_row, end_col, depth + 1)

                        if boolean_tag[mid_row, start_col] != True:
                            boolean_tag[mid_row, start_col] = True
                            reconstructed_image[mid_row, start_col] = pixels_list[pixel_idx]
                            pixel_idx += 1
                            
                        mid_point = (start_col + end_col) // 2
                        if boolean_tag[mid_row, mid_point] != True:
                            boolean_tag[mid_row, mid_point] = True
                            reconstructed_image[mid_row, mid_point] = pixels_list[pixel_idx]
                            pixel_idx += 1

                        if boolean_tag[mid_row, end_col] != True:
                            boolean_tag[mid_row, end_col] = True
                            reconstructed_image[mid_row, end_col] = pixels_list[pixel_idx]
                            pixel_idx += 1
                        # print(pixels_list[pixel_idx])
                        

                        if new_subimage1[4] <= self.max_depth:
                            new_subimages.append(new_subimage1)
                            depth = new_subimage1[4]
                        if new_subimage2[4] <= self.max_depth:
                            new_subimages.append(new_subimage2)
                            depth = new_subimage2[4]

                elif symbol == ')':
                    # No further processing needed for non-divided region
                    pass
            subimages = new_subimages
        
        # plt.imshow(boolean_tag, cmap='gray')
        # plt.title("Boolean Tag Visualization")
        # plt.colorbar(label='Stored Pixels')
        # plt.savefig("test1_mask.png")
        # plt.show()

        return boolean_tag, reconstructed_image

# if __name__ == "__main__":
#     # Load the image (test1.jpg) and convert it to grayscale
#     image = cv2.imread('test1.jpg', cv2.IMREAD_GRAYSCALE)  # Read in grayscale
    
#     # Check if the image was loaded successfully
#     if image is None:
#         print("Error: Image 'test1.jpg' not found.")
#         exit()

    
#     # Calculate MSE with an all-zeros image
#     print(np.mean(image * image))

#     # Set parameters for recursive compression
#     a = 100  # Splitting threshold parameter
#     l = 1 # Splitting threshold parameter
    
#     # Create the RecursiveImageCompression instance
#     diffusion = EdgeEnhancingDiffusion(lambda_param=10)
#     compression = RecursiveImageCompression(image, a, l)
    
#     # Perform the recursive compression and obtain the boolean tag
#     final_boolean_tag, sequence, pixel_values = compression.recursive_split()
#     reconstructed_boolean_tag, reconstructed_sparse_image = compression.reconstruct_boolean_tag(sequence, pixel_values, image.shape)
#     # Print the fraction of entries which are one in the boolean tag
#     fraction_stored = np.sum(final_boolean_tag) / final_boolean_tag.size
#     print(final_boolean_tag.size)
#     print(f"Fraction of entries which are stored (True): {fraction_stored:.4f}")
    
#     # Save the boolean tag as an image (for visualization)
#     plt.imshow(final_boolean_tag, cmap='gray')
#     plt.title("Boolean Tag Visualization")
#     plt.colorbar(label='Stored Pixels')
#     plt.savefig("test1_mask.png")
#     plt.show()

#     print("Boolean tag saved as 'test1_mask.png'")
    
#     # Save the boolean tag as an image (for visualization)
#     plt.imshow(reconstructed_boolean_tag, cmap='gray')
#     plt.title("Boolean Tag Visualization")
#     plt.colorbar(label='Stored Pixels')
#     plt.savefig("test1_reconstruted_mask.png")
#     plt.show()

#     print("Boolean tag saved as 'test1_reconstruced_mask.png'")


#     # Reconstruct the image using the boolean tag
#     image = cv2.imread('test1.jpg', cv2.IMREAD_GRAYSCALE)

#     reconstructed_image = diffusion.edge_enhancing_diffusion(image , final_boolean_tag, c=0.2, iterations=3000)
#     print(f"Reconstructed image shape: {reconstructed_image.shape}")
#     # Save the reconstructed image
#     reconstructed_image_path = "test1_reconstructed_temp.png"
#     cv2.imwrite(reconstructed_image_path, reconstructed_image)

#     plt.imshow(reconstructed_image, cmap='gray')
#     plt.title("Reconstructed Image")
#     plt.colorbar(label='Pixel Intensity')
#     plt.show()

#     print(f"Reconstructed image saved as '{reconstructed_image_path}'")
#     print("MSE ", (np.mean((reconstructed_image - image) * (reconstructed_image - image))))

#     reconstructed_image = diffusion.edge_enhancing_diffusion(reconstructed_sparse_image , reconstructed_boolean_tag, c=0.2, iterations=3000)
#     print(f"Reconstructed image shape: {reconstructed_image.shape}")
#     # Save the reconstructed image
#     reconstructed_image_path = "test1_reconstructed_actual.png"
#     cv2.imwrite(reconstructed_image_path, reconstructed_image)

#     plt.imshow(reconstructed_image, cmap='gray')
#     plt.title("Reconstructed Image")
#     plt.colorbar(label='Pixel Intensity')
#     plt.show()

#     print(f"Reconstructed image saved as '{reconstructed_image_path}'")
#     print("MSE ", (np.mean((reconstructed_image - image) * (reconstructed_image - image))))
