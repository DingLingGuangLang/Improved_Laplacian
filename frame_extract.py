import cv2
import os

def extract_frames(video_path, output_folder, frame_interval=30, start_time=0, end_time=None):
    """
    Extract frames from a video and save them as image files.
    
    Args:
        video_path: Path to the input video file (e.g., "apple.mp4").
        output_folder: Directory where extracted frames will be saved.
        frame_interval: Extract one frame every N frames (e.g., 30 means one frame per 30 frames).
        start_time: Start extraction at this time (seconds). Default is 0.
        end_time: Stop extraction at this time (seconds). Default is None (until video ends).
    """
    # Create output directory if it does not exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return
    
    # Retrieve video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"Video info: {total_frames} frames, {fps:.2f} fps, duration {duration:.2f} seconds")
    
    # Determine start and end frame indices
    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps) if end_time is not None else total_frames
    
    # Seek to the start position
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    frame_count = start_frame
    saved_count = 0
    
    while frame_count < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Save one frame every 'frame_interval' frames
        if (frame_count - start_frame) % frame_interval == 0:
            # Generate filename with 6-digit zero-padded index
            filename = f"frame_{saved_count:06d}.jpg"
            filepath = os.path.join(output_folder, filename)
            cv2.imwrite(filepath, frame)
            print(f"Saved: {filename} (original frame index {frame_count})")
            saved_count += 1
        
        frame_count += 1
    
    cap.release()
    print(f"\nExtraction complete! {saved_count} images saved to: {output_folder}")

if __name__ == "__main__":
    # ===== Configuration parameters =====
    VIDEO_FILE = "grape2.mp4"          # Name of the input video file (in the same directory)
    OUTPUT_DIR = "frames_output"       # Output folder for extracted frames
    INTERVAL = 30                      # Extract one frame every N frames (adjust based on video FPS)
    START_SEC = 0                      # Start extraction at this second
    END_SEC = None                     # End extraction at this second (None = until video ends)
    # ===================================
    
    extract_frames(VIDEO_FILE, OUTPUT_DIR, INTERVAL, START_SEC, END_SEC)