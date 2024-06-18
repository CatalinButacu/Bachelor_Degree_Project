import os
import cv2
import numpy as np


def execute_delete_empty_video_data(root_dir):
    for cfg in os.listdir(root_dir):
        cfg_path = os.path.join(root_dir, cfg)
        if not os.path.isdir(cfg_path):   
            continue

        keep_it = ['task_0001', 'task_0020', 'task_0021', 'task_0023', 'task_0024',     # press
                   'task_0008', 'task_0035', 'task_0038', 'task_0044', 'task_0088',     # pick/place
                   'task_0048', 'task_0049', 'task_0086', 'task_0120', 'task_0121',     # rotate
                   'task_0012', 'task_0026', 'task_0089', 'task_0124', 'task_0125']     # push

        for task in os.listdir(cfg_path):
            task_path = os.path.join(cfg_path, task)
            if not os.path.isdir(task_path):
                continue

            for cam in os.listdir(task_path):
                if not cam.startswith('cam'):
                    continue

                cam_path = os.path.join(task_path, cam)
                if not os.path.isdir(cam_path):
                    continue

                if task[:9] not in keep_it:
                    delete_all_jpg_from_path(cam_path)
                else:
                    timestamp_file = os.path.join(cam_path, "timestamps.npy")
                    if os.path.isfile(timestamp_file):
                        timestamps = np.load(timestamp_file, allow_pickle=True)
                        frames_color = timestamps.tolist()["color"]  # Convert ndarray to list
                        frames_depth = timestamps.tolist()["depth"]

                        color_video_file = os.path.join(cam_path, "color.mp4")
                        color_depth_file = os.path.join(cam_path, "depth.mp4")

                        if os.path.isfile(color_video_file) and os.path.isfile(color_depth_file):
                            print(f"Processing on {cam_path}")
                            extract_frames(color_video_file, frames_color, os.path.join(cam_path,"color"), True)
                            extract_frames(color_depth_file, frames_depth, os.path.join(cam_path,"depth"), False)

def extract_frames(video_file, frames, output_dir, isRgb=True):
    cap = cv2.VideoCapture(video_file)

    if not frames:
        return

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx < len(frames):
            timestamp = str(frames[frame_idx])
            frame_filename = f"{timestamp}.jpg" if isRgb else f"{timestamp}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)

            cv2.imwrite(frame_path, frame)
        else:
            break

        frame_idx += 1

    cap.release()


def delete_all_jpg_from_path(folder_path):
    if not os.path.isdir(folder_path):
        print(f"The folder {folder_path} does not exist.")
        return

    jpg_files = [f for f in os.listdir(folder_path) if f.endswith('.jpg')]

    if not jpg_files:
        print(f"Nothing to deleting on {folder_path}")
        return

    for jpg_file in jpg_files:
        file_path = os.path.join(folder_path, jpg_file)
        try:
            os.remove(file_path)
        except Exception as e:
            print(f"Could not delete {file_path}: {e}")

if __name__ == "__main__":
    root_directory = "E:\\Licentza\\RH20T\\UR5"
    execute_delete_empty_video_data(root_directory)
    print("Data successfully processed! Check the folder!")
