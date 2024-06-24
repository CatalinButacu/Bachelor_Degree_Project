import os
import cv2
import numpy as np

def compute_diff_between_two_consecutive_frames(root_dir):
    for cfg in os.listdir(root_dir):
        cfg_path = os.path.join(root_dir, cfg)
        if not os.path.isdir(cfg_path):
            continue

        keep_it = ['task_0008', 'task_0039', 'task_0065', 'task_0120']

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
                    frames_color = timestamps.tolist()["color"]  # Convert ndarray to list

                    diff_dir = os.path.join(cam_path, "diff")
                    if not os.path.exists(diff_dir):
                        os.makedirs(diff_dir)

                    for i in range(len(frames_color)):
                        if i == 0:
                            frame_path = os.path.join(cam_path, "color", '%d.jpg' % frames_color[0])
                            frame = cv2.imread(frame_path)
                            if frame is not None:
                                black_frame = np.zeros(frame.shape, np.uint8)
                                cv2.imwrite(os.path.join(diff_dir, '%d.jpg' % frames_color[0]), black_frame)
                            continue

                        pred_frame = os.path.join(cam_path, "color", '%d.jpg' % frames_color[i-1])
                        next_frame = os.path.join(cam_path, "color", '%d.jpg' % frames_color[i])

                        if os.path.exists(pred_frame) and os.path.exists(next_frame):
                            pred = cv2.imread(pred_frame)
                            next = cv2.imread(next_frame)
                            if pred is not None and next is not None:
                                diff = cv2.absdiff(pred, next)
                                cv2.imwrite(os.path.join(diff_dir, '%d.jpg' % frames_color[i]), diff)

if __name__ == "__main__":
    root_directory = "E:\\Licentza\\RH20T\\UR5"
    compute_diff_between_two_consecutive_frames(root_directory)
    print("Data successfully processed! Check the folder!")
