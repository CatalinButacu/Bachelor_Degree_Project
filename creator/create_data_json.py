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

        target_tasks = ['task_0008', 'task_0039', 'task_0065', 'task_0120']

        data[cfg] = {}
        for task in os.listdir(cfg_path):
            if task[:9] not in target_tasks:
                continue

            if task.endswith("human"):
                continue

            task_path = os.path.join(cfg_path, task)
            if not os.path.isdir(task_path):
                continue

            print(f"Processing on {task_path}")
            data[cfg][task] = {}

            # Load robot commands
            robot_command_file = os.path.join(task_path, "robot_command", "tcpcommand_timestamp.npy")
            if os.path.isfile(robot_command_file):
                robot_commands = np.load(robot_command_file)
            else:
                print(f"Warning: No robot command file found for {task_path}")
                continue

            # Filter out duplicate commands
            unique_commands = []
            for cmd in robot_commands:
                if not unique_commands or not np.array_equal(cmd[:7], unique_commands[-1][:7]):
                    unique_commands.append(cmd)
            unique_command_timestamps = [cmd[7] for cmd in unique_commands]

            for cam in os.listdir(task_path):
                if not cam.startswith('cam'):
                    continue

                cam_path = os.path.join(task_path, cam)
                if not os.path.isdir(cam_path):
                    continue

                timestamp_file = os.path.join(cam_path, "timestamps.npy")
                if os.path.isfile(timestamp_file):
                    timestamps = np.load(timestamp_file, allow_pickle=True)
                    color_timestamps = timestamps.tolist()["color"]
                    filtered_timestamps = [ts for ts in color_timestamps if ts in unique_command_timestamps]
                    data[cfg][task][cam] = filtered_timestamps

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