import open3d as o3d
import numpy as np
import cv2

# Create an RGBD image
color_path = r"E:\Licentza\RH20T\UR5\RH20T_cfg4\task_0008_user_0010_scene_0006_cfg_0004\cam_104422070011\color\1631686610873.jpg"
depth_path = r"E:\Licentza\RH20T\UR5\RH20T_cfg4\task_0008_user_0010_scene_0006_cfg_0004\cam_104422070011\depth\1631686610873.jpg"
color_raw = o3d.io.read_image(color_path)
depth_raw = o3d.io.read_image(depth_path)

depth_np = np.asarray(depth_raw)
depth_np_cropped = depth_np[:360, :]

depth_image_cropped = o3d.geometry.Image(depth_np_cropped)

rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(color_raw, depth_image_cropped)

# Define camera intrinsic parameters
intrinsic_o3d = o3d.camera.PinholeCameraIntrinsic(
    o3d.camera.PinholeCameraIntrinsicParameters.PrimeSenseDefault)

# Define extrinsic parameters (identity matrix for simplicity)
extrinsic = np.eye(4)

# Create point cloud
pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image, intrinsic_o3d, extrinsic=extrinsic)

# Check the point cloud
print(pcd)
print("Number of points in point cloud:", len(pcd.points))

# Visualize the point cloud
o3d.visualization.draw_geometries([pcd])
