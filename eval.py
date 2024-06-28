import os
import torch
from torch.utils.data import DataLoader
import numpy as np
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt

from dataset.rh20t import RH20TDataset, collate_fn
from models.policy import ACTPolicy


def main(args):
    # Command line parameters
    ckpt_dir = args['ckpt_dir']
    dataset_root = args['dataset_root']
    task_name = args['task_name']
    batch_size = args['batch_size']

    # Fixed parameters
    camera_names = ['top']
    state_dim = 8
    chunk_size = 20

    # Policy configuration
    policy_config = {
        'num_queries': chunk_size,
        'kl_weight': 10,
        'hidden_dim': 512,
        'dim_feedforward': 3200,
        'backbone': 'resnet18',
        'enc_layers': 4,
        'dec_layers': 7,
        'nheads': 8,
        'camera_names': camera_names,
        'state_dim': state_dim
    }

    device = torch.device('cpu' if torch.cuda.is_available() else 'cpu')

    # Load the model
    ckpt_path = os.path.join(ckpt_dir, 'policy_best.ckpt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    policy = ACTPolicy(policy_config)
    policy.load_state_dict(checkpoint)
    policy.to(device)
    policy.eval()
    # Prepare dataset and dataloader
    val_dataset = RH20TDataset(dataset_root, ['RH20T_cfg3', 'RH20T_cfg4'], 'val', num_input=1, horizon=1 + chunk_size,
                                top_down_view=False, selected_tasks=[task_name])
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    evaluate(policy, val_dataloader, device)


def evaluate(policy, dataloader, device):
    with torch.no_grad():
        all_predicted_actions = []
        all_target_actions = []

        it = 0
        for batch in tqdm(dataloader, desc=f"Evaluating {task_name}"):
            data = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            predicted_actions = policy(data['input_frame_tcp_normalized'], data['input_frame_list'])
            target_actions = data['target_frame_tcp_normalized']

            all_predicted_actions.append(predicted_actions.cpu().numpy())
            all_target_actions.append(target_actions.cpu().numpy())

            it += 1
            if it % 12 == 0: break

        # Concatenate all batches
        all_predicted_actions = np.concatenate(all_predicted_actions, axis=0)
        all_target_actions = np.concatenate(all_target_actions, axis=0)

        # Plot each action in its own subplot within a single figure
        action_names = ['waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate', 'gripper']
        num_actions = all_predicted_actions.shape[2]

        fig, axs = plt.subplots(num_actions, 1, figsize=(10, 4 * num_actions), sharex=True)
        fig.suptitle('Evolution of Actions')

        for i in range(num_actions):
            predicts = all_predicted_actions[:, i,i]
            targets = all_target_actions[:, i,i]

            axs[i].plot(targets, label='Target', linestyle='--')
            axs[i].plot(predicts, label='Predicted')
            axs[i].set_ylabel(action_names[i] if i < len(action_names) else 'Gripper')
            axs[i].legend()
            axs[i].grid(True)

        axs[-1].set_xlabel('Sample')
        plt.tight_layout()
        plt.savefig('action_evolution.png', dpi=300)
        plt.show()

        # Print numerical results
        for i in range(all_predicted_actions.shape[0]):
            print(f"Sample {i + 1}:")
            print("Predicted actions:")
            print(all_predicted_actions[i])
            print("Target actions:")
            print(all_target_actions[i])
            print("-------------------")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    isDebug = False
    ckpt_dir = r"logs/v4.0_all_combined/iter2.1/"
    dataset_root = r"E:\Licentza\RH20T\UR5"
    task_name = "task_0008"
    batch_size = 24

    parser.add_argument('--ckpt_dir', action='store', type=str, help='ckpt_dir', default=ckpt_dir, required=isDebug)
    parser.add_argument('--dataset_root', action='store', type=str, help='dataset_root', default=dataset_root,
                        required=isDebug)
    parser.add_argument('--task_name', action='store', type=str, help='task_name', default=task_name, required=isDebug)
    parser.add_argument('--batch_size', action='store', type=int, help='batch_size', default=batch_size,
                        required=isDebug)

    args = parser.parse_args()
    main(vars(args))