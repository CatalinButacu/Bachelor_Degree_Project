import os


def execute_delete_empty_video_data(root_dir):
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

                timestamp_file = os.path.join(cam_path, "timestamps.npy")
                if os.path.isfile(timestamp_file):
                    mp4_files = [f for f in os.listdir(cam_path) if f.endswith('.mp4')]
                    if not mp4_files:
                        # Deleting the timestamps.npy file
                        try:
                            os.remove(timestamp_file)
                        except OSError as e:
                            print(f"Error deleting {timestamp_file}: {e.strerror} - {e.filename}")

                        # Deleting the folder
                        try:
                            os.rmdir(cam_path)
                            print(f"Deleted folder {cam_path}")
                        except OSError as e:
                            print(f"Error deleting folder {cam_path}: {e.strerror} - {e.filename}")


if __name__ == "__main__":
    root_directory = "E:\\Licentza\\RH20T\\UR5"
    execute_delete_empty_video_data(root_directory)
    print("Data successfully processed! Check the folder!")
