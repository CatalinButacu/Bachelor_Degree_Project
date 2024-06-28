import os
import cv2
import numpy as np

def process_images_and_calculate_global_values(root_dir):
    pixel_count = 0
    pixel_sum = np.zeros(3)
    pixel_sum_squared = np.zeros(3)

    for cfg in os.listdir(root_dir):
        cfg_path = os.path.join(root_dir, cfg)
        if not os.path.isdir(cfg_path):
            continue

        keep_it = ['task_0008']

        for task in os.listdir(cfg_path):
            if task[:9] not in keep_it:
                continue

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
                    timestamps = np.load(timestamp_file, allow_pickle=True)
                    frames_color = timestamps.tolist()["color"]

                    for i in range(len(frames_color)):
                        frame_path = os.path.join(cam_path, "color", f'{frames_color[i]}.jpg')

                        if os.path.exists(frame_path):
                            frame = cv2.imread(frame_path)

                            if frame is not None:
                                # Normalize the image to [0, 1]
                                frame_normalized = frame.astype(np.float32) / 255.0

                                pixel_count += frame_normalized.shape[0] * frame_normalized.shape[1]
                                pixel_sum += np.sum(frame_normalized, axis=(0, 1))
                                pixel_sum_squared += np.sum(frame_normalized ** 2, axis=(0, 1))

    # Calculate global values for each channel
    global_mean = pixel_sum / pixel_count
    global_var = (pixel_sum_squared / pixel_count) - (global_mean ** 2)
    global_std = np.sqrt(global_var)

    # Save global results
    results_dir = os.path.join(root_dir, "global_results")
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    with open(os.path.join(results_dir, 'global_results.txt'), 'w') as f:
        for i, color in enumerate(['Blue', 'Green', 'Red']):
            f.write(f"Global Mean ({color}): {global_mean[i]}\n")
            f.write(f"Global Standard Deviation ({color}): {global_std[i]}\n")
            f.write("\n")

    return global_mean, global_std

if __name__ == "__main__":
    root_directory = "E:\\Licentza\\RH20T\\UR5"
    mean, std = process_images_and_calculate_global_values(root_directory)
    print("Processing complete.")
    for i, color in enumerate(['Blue', 'Green', 'Red']):
        print(f"Global Mean ({color}): {mean[i]}")
        print(f"Global Standard Deviation ({color}): {std[i]}")
    print("Check the 'global_results' folder for detailed results.")