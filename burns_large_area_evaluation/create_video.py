import cv2
import os
import re


def get_subdirectories(parent_dir):
    """Gets a sorted list of numerical subdirectories."""
    subdirectories = [
        d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d))
    ]
    # Filter for directories that are numbers
    subdirectories = [d for d in subdirectories if re.match(r"^\d+$", d)]
    # Sort numerically
    subdirectories.sort(key=int)
    return subdirectories


def create_video_from_images(image_folder, target_img, fps=10):
    """
    Creates a video from a sequence of images in numbered folders.

    Args:
        image_folder (str): The parent directory containing the numbered folders.
        video_name (str): The name of the output video file.
        fps (int, optional): Frames per second for the output video. Defaults to 30.
    """
    subdirectories = get_subdirectories(image_folder)
    if not subdirectories:
        print("No numbered subdirectories found.")
        return

    # Get image dimensions from the first image
    first_image_path = os.path.join(image_folder, subdirectories[0], target_img)
    if not os.path.exists(first_image_path):
        print(f"Error: {first_image_path} not found.")
        return

    frame = cv2.imread(first_image_path)
    height, width, layers = frame.shape
    size = (width, height)

    # Initialize video writer
    if target_img == "Depth_Mask.png":
        video_name = f"{current_directory}/mask_output_video.mp4"
    else:
        video_name = f"{current_directory}/color_output_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Or use 'XVID', 'MJPG', etc.
    out = cv2.VideoWriter(video_name, fourcc, fps, size)

    # Write frames to video
    for subdir in subdirectories:
        img_path = os.path.join(image_folder, subdir, target_img)
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            out.write(img)
            print(f"Added frame from {img_path}")
        else:
            print(f"Warning: {img_path} not found. Skipping.")

    out.release()
    print(f"Video '{video_name}' created successfully.")


if __name__ == "__main__":
    # Get the current directory where the script is located
    current_directory = "./data/14x14_square/trial2/"
    # target_img = "Depth_Mask.png"
    target_img1 = "color.jpg"
    #create_video_from_images(current_directory, target_img, fps=1)
    create_video_from_images(current_directory, target_img1, fps=10)
