import numpy as np
import tkinter as tk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize


class UR5Robot:
    def __init__(self):
        self.lengths = [0.0892, 0.425, 0.392, 0.1093, 0.09475, 0.0825]
        self.joints = [np.array([0, 0, 0])]
        self.orientations = [np.eye(3) for _ in range(6)]

    def forward_kinematics(self, angles):
        current_pos = np.array([0, 0, 0])
        current_orientation = np.eye(3)

        self.joints = [current_pos]
        self.orientations = [current_orientation]

        for i, angle in enumerate(angles):
            axis = [0, 0, 1] if i != 1 else [0, 1, 0]
            rotation = self.rotation_matrix(axis, angle)
            current_orientation = np.dot(current_orientation, rotation)

            direction = [0, 0, 1] if i != 1 else [0, 1, 0]
            translation = np.dot(current_orientation, np.array(direction) * self.lengths[i])
            current_pos = current_pos + translation

            self.joints.append(current_pos)
            self.orientations.append(current_orientation)

        return self.joints[-1]  # Return TCP position

    def inverse_kinematics(self, target_pos):
        def objective(angles):
            current_pos = self.forward_kinematics(angles)
            return np.linalg.norm(current_pos - target_pos)

        initial_guess = [0, 0, 0, 0, 0, 0]
        bounds = [(-np.pi, np.pi)] * 6
        result = minimize(objective, initial_guess, method='L-BFGS-B', bounds=bounds)

        return result.x

    @staticmethod
    def rotation_matrix(axis, theta):
        axis = np.asarray(axis)
        axis = axis / np.sqrt(np.dot(axis, axis))
        a = np.cos(theta / 2.0)
        b, c, d = -axis * np.sin(theta / 2.0)
        aa, bb, cc, dd = a * a, b * b, c * c, d * d
        bc, ad, ac, ab, bd, cd = b * c, a * d, a * c, a * b, b * d, c * d
        return np.array([[aa + bb - cc - dd, 2 * (bc + ad), 2 * (bd - ac)],
                         [2 * (bc - ad), aa + cc - bb - dd, 2 * (cd + ab)],
                         [2 * (bd + ac), 2 * (cd - ab), aa + dd - bb - cc]])


class RobotAnimationApp:
    def __init__(self, master):
        self.master = master
        self.master.title("UR5 Robot Arm Animation")

        self.robot = UR5Robot()
        self.start_pos = np.array([0.5, 0.5, 0.5])
        self.end_pos = np.array([-0.3, -0.7, 0.3])
        self.num_frames = 100
        self.current_frame = 0

        self.fig = Figure(figsize=(12, 8))
        self.ax = self.fig.add_subplot(121, projection='3d')
        self.angle_ax = self.fig.add_subplot(122)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.master)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)

        self.line, = self.ax.plot([], [], [], 'bo-', linewidth=2, markersize=6)
        self.tcp_trajectory, = self.ax.plot([], [], [], 'r--', linewidth=1)
        self.quivers = []
        self.labels = []

        self.angle_lines = [self.angle_ax.plot([], [], label=f'Joint {i + 1}')[0] for i in range(6)]
        self.angle_ax.legend()
        self.angle_ax.set_xlim(0, self.num_frames)
        self.angle_ax.set_ylim(-np.pi, np.pi)
        self.angle_ax.set_title('Joint Angles')
        self.angle_ax.set_xlabel('Frame')
        self.angle_ax.set_ylabel('Angle (radians)')

        self.tcp_positions = []
        self.angle_history = [[] for _ in range(6)]

        self.init_plot()
        self.update_plot()

        self.master.after(50, self.animate)

    def init_plot(self):
        self.ax.set_xlim(-1, 1)
        self.ax.set_ylim(-1, 1)
        self.ax.set_zlim(0, 1)
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')
        self.ax.set_title('UR5 Robot Arm Motion')

    def update_plot(self):
        t = self.current_frame / (self.num_frames - 1)
        current_pos = self.start_pos + t * (self.end_pos - self.start_pos)

        angles = self.robot.inverse_kinematics(current_pos)
        self.robot.forward_kinematics(angles)

        joints = np.array(self.robot.joints)
        self.line.set_data(joints[:, 0], joints[:, 1])
        self.line.set_3d_properties(joints[:, 2])

        # Update TCP trajectory
        self.tcp_positions.append(joints[-1])
        tcp_trajectory = np.array(self.tcp_positions)
        self.tcp_trajectory.set_data(tcp_trajectory[:, 0], tcp_trajectory[:, 1])
        self.tcp_trajectory.set_3d_properties(tcp_trajectory[:, 2])

        # Remove old quivers and labels
        for quiver in self.quivers:
            quiver.remove()
        for label in self.labels:
            label.remove()
        self.quivers = []
        self.labels = []

        # Add new quivers and labels
        for i, (joint, orientation) in enumerate(zip(self.robot.joints, self.robot.orientations)):
            for color, vec in zip(['r', 'g', 'b'], orientation.T):
                quiver = self.ax.quiver(*joint, *vec, color=color, length=0.05)
                self.quivers.append(quiver)

            if i < len(self.robot.joints) - 1:
                midpoint = (joint + self.robot.joints[i + 1]) / 2
                label = self.ax.text(*midpoint, f'Arm {i + 1}', fontsize=8)
                self.labels.append(label)

        # Update angle history and plot
        for i, angle in enumerate(angles):
            self.angle_history[i].append(angle)
            self.angle_lines[i].set_data(range(len(self.angle_history[i])), self.angle_history[i])

        self.canvas.draw()

    def animate(self):
        if self.current_frame < self.num_frames:
            self.update_plot()
            self.current_frame += 1
            self.master.after(50, self.animate)
        else:
            self.current_frame = 0
            self.tcp_positions = []
            self.angle_history = [[] for _ in range(6)]
            self.master.after(10000, self.animate)  # Restart animation after a 1-second pause


if __name__ == "__main__":
    root = tk.Tk()
    app = RobotAnimationApp(root)
    root.mainloop()