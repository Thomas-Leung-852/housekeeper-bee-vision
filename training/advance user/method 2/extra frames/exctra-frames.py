import cv2
import os

def get_total_frames(video_path) -> int:
    vidcap = cv2.VideoCapture(video_path)
    total_frames = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Total frames: {total_frames}")
    vidcap.release()    
    return total_frames

def extract_frames(video_path, output_folder, frame_interval=10):
    # Create output directory if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Open the video file
    vidcap = cv2.VideoCapture(video_path)
    total_frames = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))    
    success, image = vidcap.read()
    count = 0
    saved_count = 0

    print(f"Starting extraction from: {video_path}")

    while success:
        # Only save every 'frame_interval' frames
        if count % frame_interval == 0:
            file_name = f"{file_prefix}_frame_{saved_count:04d}.jpg"
            save_path = os.path.join(output_folder, file_name)
            cv2.imwrite(save_path, image)
            saved_count += 1
        
        success, image = vidcap.read()
        count += 1

    vidcap.release()
    print(f"Done! Saved {saved_count} images to {output_folder}")

# --- SETTINGS ---
video_input = "./video/class 2/03.MOV" # Your video file
output_dir = "./dataset_images"          # Where images go
gen_imgs = 50
interval = int(get_total_frames(video_input) / gen_imgs)    # 15                         
file_prefix = 'class_2_set_3_'

print(f"interval: {interval}")
extract_frames(video_input, output_dir, interval)

