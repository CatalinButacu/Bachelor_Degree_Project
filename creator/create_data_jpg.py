import os
import numpy as np
import json
import cv2


def execute_parse_video_data(root_dir):
    for cfg in os.listdir(root_dir):
        cfg_path = os.path.join(root_dir, cfg)
        if not os.path.isdir(cfg_path):
            continue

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

                delete_all_jpg_from_path(cam_path)

                timestamp_file = os.path.join(cam_path, "timestamps.npy")
                if os.path.isfile(timestamp_file):
                    timestamps = np.load(timestamp_file, allow_pickle=True)
                    frames = timestamps.tolist()["color"]  # Convert ndarray to list

                    video_file = os.path.join(cam_path, "color.mp4")
                    if os.path.isfile(video_file):
                        extract_frames(video_file, frames, cam_path)


def extract_frames(video_file, frames, output_dir):
    cap = cv2.VideoCapture(video_file)

    if not frames:
        print(f"No timestamps found in {video_file}")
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
            frame_filename = f"color_{timestamp}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)

            cv2.imwrite(frame_path, frame)
            # print(f"Frame {frame_idx} written to {frame_path}")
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
        print("No .jpg files found in the folder.")
        return

    for jpg_file in jpg_files:
        file_path = os.path.join(folder_path, jpg_file)
        try:
            os.remove(file_path)
        except Exception as e:
            print(f"Could not delete {file_path}: {e}")

if __name__ == "__main__":
    root_directory = "E:\\Licentza\\RH20T\\UR5"
    execute_parse_video_data(root_directory)
    print(f"Data successfully saved! Check the folder!")
