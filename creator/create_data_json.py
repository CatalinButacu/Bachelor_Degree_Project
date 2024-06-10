import os
import numpy as np
import json
import cv2

def collect_data(root_dir):
    data = {}
    for cfg in os.listdir(root_dir):
        cfg_path = os.path.join(root_dir, cfg)
        if not os.path.isdir(cfg_path):
            continue

        data[cfg] = {}
        for task in os.listdir(cfg_path):
            if task.endswith("human"):
                continue

            task_path = os.path.join(cfg_path, task)
            if not os.path.isdir(task_path):
                continue

            print(f"Processing on {task_path}")
            data[cfg][task] = {}
            for cam in os.listdir(task_path):
                if not cam.startswith('cam'):
                    continue

                cam_path = os.path.join(task_path, cam)
                if not os.path.isdir(cam_path):
                    continue

                timestamp_file = os.path.join(cam_path, "timestamps.npy")
                if os.path.isfile(timestamp_file):
                    timestamps = np.load(timestamp_file, allow_pickle=True)
                    data[cfg][task][cam] = timestamps.tolist()["color"]  # Convert ndarray to list
    return data

def save_json(data, output_file):
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=4)

if __name__ == "__main__":
    root_directory = "E:\\Licentza\\RH20T\\UR5"  
    output_file = "dataset\\rh20t_cleaned_data.json"
    data = collect_data(root_directory)
    save_json(data, output_file)
    print(f"Data successfully saved to {output_file}")
