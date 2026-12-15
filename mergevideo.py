import cv2
import os
import glob
from pathlib import Path
import argparse

def images_to_video(input_folder, output_path, fps=60, sort_by='name'):
    """
    Convert a folder of images to a video file
    
    Args:
        input_folder: Path to folder containing images
        output_path: Output video file path
        fps: Frames per second for the video
        sort_by: How to sort images ('name', 'modified', 'created')
    """
    
    # Supported image extensions
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    
    # Get all image files
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(input_folder, ext)))
        image_files.extend(glob.glob(os.path.join(input_folder, ext.upper())))
    
    if not image_files:
        print(f"No image files found in {input_folder}")
        return False
    
    # Sort images
    if sort_by == 'name':
        image_files.sort()
    elif sort_by == 'modified':
        image_files.sort(key=os.path.getmtime)
    elif sort_by == 'created':
        image_files.sort(key=os.path.getctime)
    
    print(f"Found {len(image_files)} images")
    print(f"First image: {os.path.basename(image_files[0])}")
    print(f"Last image: {os.path.basename(image_files[-1])}")
    
    # Read first image to get dimensions
    first_image = cv2.imread(image_files[0])
    if first_image is None:
        print(f"Could not read first image: {image_files[0]}")
        return False
    
    height, width, channels = first_image.shape
    print(f"Video dimensions: {width}x{height}")
    
    # Define codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # You can also use 'XVID'
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not video_writer.isOpened():
        print("Error: Could not open video writer")
        return False
    
    # Process each image
    for i, image_path in enumerate(image_files):
        img = cv2.imread(image_path)
        
        if img is None:
            print(f"Warning: Could not read {image_path}, skipping...")
            continue
        
        # Resize image if dimensions don't match
        if img.shape[:2] != (height, width):
            img = cv2.resize(img, (width, height))
        
        video_writer.write(img)
        
        # Progress update
        if (i + 1) % 50 == 0 or i == len(image_files) - 1:
            print(f"Processed {i + 1}/{len(image_files)} images")
    
    # Release video writer
    video_writer.release()
    cv2.destroyAllWindows()
    
    print(f"Video saved successfully: {output_path}")
    return True

def batch_process_folders(parent_folder, output_folder, fps=30):
    """
    Process multiple subfolders, creating one video per subfolder
    """
    parent_path = Path(parent_folder)
    output_path = Path(output_folder)
    output_path.mkdir(exist_ok=True)
    
    subfolders = [f for f in parent_path.iterdir() if f.is_dir()]
    
    if not subfolders:
        print(f"No subfolders found in {parent_folder}")
        return
    
    for subfolder in subfolders:
        video_name = f"{subfolder.name}.mp4"
        video_path = output_path / video_name
        
        print(f"\nProcessing folder: {subfolder.name}")
        success = images_to_video(str(subfolder), str(video_path), fps)
        
        if success:
            print(f"Created: {video_path}")
        else:
            print(f"Failed to create video for: {subfolder.name}")

def create_video_with_text_overlay(input_folder, output_path, fps=30, text_template=None):
    """
    Create video with text overlay on each frame
    
    Args:
        text_template: Function that takes filename and returns text to overlay
    """
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(input_folder, ext)))
        image_files.extend(glob.glob(os.path.join(input_folder, ext.upper())))
    
    if not image_files:
        print(f"No images found in {input_folder}")
        return False
    
    image_files.sort()
    
    # Get dimensions from first image
    first_img = cv2.imread(image_files[0])
    height, width = first_img.shape[:2]
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1
    color = (255, 255, 255)  # White text
    thickness = 2
    
    for i, img_path in enumerate(image_files):
        img = cv2.imread(img_path)
        
        if img is None:
            continue
        
        # Resize if needed
        if img.shape[:2] != (height, width):
            img = cv2.resize(img, (width, height))
        
        # Add text overlay if template provided
        if text_template:
            filename = os.path.basename(img_path)
            text = text_template(filename)
            
            # Get text size and position
            text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
            text_x = 10
            text_y = 30
            
            # Add background rectangle for better text visibility
            cv2.rectangle(img, (text_x-5, text_y-25), (text_x+text_size[0]+5, text_y+5), (0,0,0), -1)
            cv2.putText(img, text, (text_x, text_y), font, font_scale, color, thickness)
        
        video_writer.write(img)
        
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(image_files)} images")
    
    video_writer.release()
    print(f"Video with overlay saved: {output_path}")
    return True

def create_smooth_interpolated_video(input_folder, output_path, fps=60, duplicate_frames=3):
    """
    Create very smooth video by duplicating each frame multiple times
    and optionally adding slight motion blur between frames
    """
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(input_folder, ext)))
        image_files.extend(glob.glob(os.path.join(input_folder, ext.upper())))
    
    if not image_files:
        print(f"No image files found in {input_folder}")
        return False
    
    image_files.sort()
    print(f"Found {len(image_files)} images, creating {len(image_files) * duplicate_frames} frames")
    
    # Read first image to get dimensions
    first_image = cv2.imread(image_files[0])
    height, width, channels = first_image.shape
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for i, image_path in enumerate(image_files):
        img = cv2.imread(image_path)
        
        if img is None:
            continue
        
        # Resize if needed
        if img.shape[:2] != (height, width):
            img = cv2.resize(img, (width, height))
        
        # Write the same frame multiple times for smooth playback
        for frame_copy in range(duplicate_frames):
            video_writer.write(img)
        
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(image_files)} images")
    
    video_writer.release()
    print(f"Smooth video saved: {output_path}")
    return True
    # Example 1: Basic conversion
    input_folder = "path/to/your/images"  # Change this path
    output_video = "output_video.mp4"
    
    # Convert images to video
    success = images_to_video(input_folder, output_video, fps=24)
    
    # Example 2: Batch process multiple folders
    # batch_process_folders("parent_folder_with_subfolders", "output_videos_folder", fps=30)
    
    # Example 3: Video with filename overlay
    def filename_overlay(filename):
        return f"File: {filename}"
    
    # create_video_with_text_overlay(input_folder, "video_with_text.mp4", fps=24, text_template=filename_overlay)

if __name__ == "__main__":
    # Command line interface
    parser = argparse.ArgumentParser(description='Convert images to video')
    parser.add_argument('input_folder', help='Path to folder containing images')
    parser.add_argument('output_video', help='Output video file path')
    parser.add_argument('--fps', type=int, default=30, help='Frames per second (default: 30)')
    parser.add_argument('--sort', choices=['name', 'modified', 'created'], default='name', 
                       help='Sort method for images (default: name)')
    
    args = parser.parse_args()
    
    # Run conversion
    images_to_video(args.input_folder, args.output_video, args.fps, args.sort)

# For direct script usage without command line:
# Uncomment and modify these lines:
# input_folder = "/path/to/your/images"
# output_video = "my_video.mp4" 
# images_to_video(input_folder, output_video, fps=24)