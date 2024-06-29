import os
import traceback

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.profiler import profile, record_function, ProfilerActivity

from torch.utils.data import DataLoader
import numpy as np
import argparse
import matplotlib.pyplot as plt
from copy import deepcopy
from tqdm import tqdm

from dataset.rh20t import RH20TDataset, collate_fn, RH20TDataPrefetcher
from dataset.utils import compute_dict_mean, set_seed, detach_dict
from models.policy import ACTPolicy
from datetime import timedelta
import time

import wandb
wandb.require("core")


def main(args):
    set_seed(1)
    # command line parameters
    ckpt_dir = args['ckpt_dir']
    task_name = args['task_name']
    dataset_root = args['dataset_root']
    batch_size = args['batch_size']
    num_epochs = args['num_epochs']
    chunk_size = args['chunk_size']
    save_epoch = args['save_epoch']
    resume_ckpt = args['resume_ckpt']

    pos_emb_method = args['pos_emb_method']
    max_position_embeddings = args['max_position_embeddings']
    fourier_scale = args['fourier_scale']


    # get task parameters
    camera_names = ['top']
    state_dim = 8

    # fixed parameters
    backbone = 'resnet18'
    enc_layers = 4
    dec_layers = 7
    nheads = 8
    # configuratia de constructie a modelului
    policy_config = {'lr': args['lr'],
                     'num_queries': chunk_size,
                     'kl_weight': args['kl_weight'],
                     'hidden_dim': args['hidden_dim'],
                     'dim_feedforward': args['dim_feedforward'],
                     'lr_backbone': args['lr'],
                     'backbone': backbone,
                     'enc_layers': enc_layers,
                     'dec_layers': dec_layers,
                     'nheads': nheads,
                     'camera_names': camera_names,
                     'state_dim': state_dim,
                     'position_embedding': pos_emb_method,   # ('sine', 'learned', 'fourier', 'rotary')
                     'attention_type': 'multihead' if pos_emb_method != 'rotary' else 'rotary',
                     'max_position_embeddings': max_position_embeddings,  # RotaryPositionEmbedding
                     'fourier_scale': fourier_scale   # FourierFeaturePositionEncoding
                     }

    # configuratia setului de antrenare
    config = {
        'num_epochs': num_epochs,
        'ckpt_dir': ckpt_dir,
        'state_dim': state_dim,
        'lr': args['lr'],
        'policy_config': policy_config,
        'task_name': task_name,
        'seed': args['seed'],
        'camera_names': camera_names,
        'save_epoch': save_epoch,
        'resume_ckpt': resume_ckpt
    }

    # trasnfer learning component
    # Încărcarea modelului pre-antrenat
    # pretrained_model = ACTPolicy(policy_config)
    # pretrained_model.load_state_dict(torch.load('path_to_pretrained_model.ckpt'))
    # Apelarea funcției de transfer learning
    # best_ckpt_info = train_transfer_learning(train_prefetcher, val_prefetcher, config, pretrained_model)

    # Define task configuration
    task_config = ['RH20T_cfg3', 'RH20T_cfg4']
    
    # Create training dataset
    train_dataset = RH20TDataset(dataset_root,
                                task_config_list=task_config, 
                                split='train', 
                                num_input=1,                    # input frame per sample
                                horizon=1 + chunk_size,         # Prediction window
                                top_down_view=True,             # Use top-down view
                                selected_tasks=[task_name])     # Filter to the specific task to train/validate
    
    # Create validation dataset
    val_dataset = RH20TDataset(dataset_root,
                                task_config_list=task_config, 
                                split='val', 
                                num_input=1,                    # input frame per sample
                                horizon=1 + chunk_size,         # Prediction window
                                top_down_view=True,             # Use top-down view
                                selected_tasks=[task_name])     # Filter to the specific task to train/validate

    # Create training dataloader
    train_dataloader = DataLoader(dataset=train_dataset, 
                                batch_size=batch_size, 
                                shuffle=True, 
                                num_workers=0,
                                collate_fn=collate_fn)
    
    # Create validation dataloader
    val_dataloader = DataLoader(dataset=val_dataset, 
                                batch_size=batch_size, 
                                shuffle=False, 
                                num_workers=0,
                                collate_fn=collate_fn)

    if not os.path.exists(ckpt_dir):
        os.makedirs(ckpt_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_prefetcher = RH20TDataPrefetcher(train_dataloader, device)
    val_prefetcher = RH20TDataPrefetcher(val_dataloader, device)

    best_ckpt_info = train_bc(train_prefetcher, val_prefetcher, config)
    best_epoch, min_val_loss, best_state_dict = best_ckpt_info

    # save best checkpoint
    ckpt_path = os.path.join(ckpt_dir, f'policy_best.ckpt')
    torch.save(best_state_dict, ckpt_path)
    print(f'Best ckpt, val loss {min_val_loss:.6f} @ epoch{best_epoch}')


    # sample_batch = next(iter(val_dataloader))
    # visualize_activations(best_ckpt_info, sample_batch)


def forward_pass(data, policy, device):
    image_data = data['input_frame_list']
    qpos_data = data['input_frame_tcp_normalized']
    action_data = data['target_frame_tcp_normalized']
    is_pad = data['padding_mask']
    image_data, qpos_data, action_data, is_pad = image_data.to(device), qpos_data.to(device), action_data.to(
        device), is_pad.to(device)
    return policy(qpos_data, image_data, action_data, is_pad)


def train_bc(train_datafetch, val_datafetch, config):
    global epoch_train_loss, epoch_summary
    wandb.init(project="diploma-2024", config=config)
    scaler = GradScaler(enabled=config.get('use_mixed_precision', True))

    num_epochs = config['num_epochs']
    ckpt_dir = config['ckpt_dir']
    seed = config['seed']
    policy_config = config['policy_config']

    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    policy = ACTPolicy(policy_config).to(device)

    if config['resume_ckpt'] is not None:
        policy.load_state_dict(torch.load(config['resume_ckpt'], map_location=device))
        print('Loaded checkpoint from %s' % (config['resume_ckpt']))

    optimizer = policy.configure_optimizers()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=6)

    train_history = []
    validation_history = []
    min_val_loss = np.inf
    best_ckpt_info = None

    for epoch in range(num_epochs):
        local_start = time.perf_counter()
        print(f'\nEpoch {epoch}')

        # Training
        train_loss, train_metrics = train_epoch(policy, train_datafetch, optimizer, scaler, device, config)
        train_history.append(train_loss)
        print(f'Train loss: {train_loss:.5f}')

        # Validation
        val_loss, val_metrics = validate(policy, val_datafetch, device)
        validation_history.append(val_loss)
        print(f'Val loss: {val_loss:.5f}')

        if val_loss < min_val_loss:
            min_val_loss = val_loss
            best_ckpt_info = (epoch, min_val_loss, deepcopy(policy.state_dict()))

        # Learning rate scheduling
        scheduler.step(val_loss)

        # Checkpointing
        if epoch % config["save_epoch"] == 0:
            save_checkpoint(policy, epoch, seed, ckpt_dir)

        # Logging
        wandb.log({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": optimizer.param_groups[0]['lr'],
            **train_metrics,
            **val_metrics
        })

        local_end = time.perf_counter()
        print_epoch_time(local_start, local_end, epoch)

    # Save final model
    save_checkpoint(policy, 'last', seed, ckpt_dir)

    # Save best model
    best_epoch, min_val_loss, best_state_dict = best_ckpt_info
    save_checkpoint(policy, f'best_epoch_{best_epoch}', seed, ckpt_dir, state_dict=best_state_dict)
    print(f'Training finished:\nSeed {seed}, val loss {min_val_loss:.6f} at epoch {best_epoch}')

    return best_ckpt_info

def train_transfer_learning(train_datafetch, val_datafetch, config, pretrained_model):
    wandb.init(project="diploma-2024-transfer", config=config)
    scaler = GradScaler(enabled=config.get('use_mixed_precision', False))

    num_epochs = config['num_epochs']
    ckpt_dir = config['ckpt_dir']
    seed = config['seed']
    policy_config = config['policy_config']

    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    policy = pretrained_model.to(device)
    policy.backbones[0][0].body.conv1 = nn.Conv2d(3, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)

    for param in policy.parameters():
        param.requires_grad = False

    policy.new_fc = nn.Sequential(
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, policy_config['num_classes'])
    )

    for param in policy.new_fc.parameters():
        param.requires_grad = True

    optimizer = torch.optim.Adam(policy.new_fc.parameters(), lr=policy_config['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    train_history = []
    validation_history = []
    min_val_loss = np.inf
    best_ckpt_info = None

    for epoch in range(num_epochs):
        local_start = time.perf_counter()
        print(f'\nEpoch {epoch}')

        # Antrenare
        train_loss = train_epoch(policy, train_datafetch.loader, optimizer, scaler, device, config)
        train_history.append(train_loss)
        print(f'Train loss: {train_loss:.5f}')

        # Validare
        val_loss = validate(policy, val_datafetch.loader, device)
        validation_history.append(val_loss)
        print(f'Val loss:   {val_loss:.5f}')

        if val_loss < min_val_loss:
            min_val_loss = val_loss
            best_ckpt_info = (epoch, min_val_loss, deepcopy(policy.state_dict()))

        # Actualizare rată de învățare
        scheduler.step(val_loss)

        # Salvare checkpoint
        if epoch % config["save_epoch"] == 0:
            save_checkpoint(policy, epoch, seed, ckpt_dir)
            # plot_history(train_history, validation_history, epoch, ckpt_dir, seed)

        # Logging
        wandb.log({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": optimizer.param_groups[0]['lr']
        })

        local_end = time.perf_counter()
        print_epoch_time(local_start, local_end, epoch)

    # Salvare model final
    save_checkpoint(policy, 'last', seed, ckpt_dir)

    # Salvare cel mai bun model
    best_epoch, min_val_loss, best_state_dict = best_ckpt_info
    save_checkpoint(policy, f'best_epoch_{best_epoch}', seed, ckpt_dir, state_dict=best_state_dict)
    print(f'Transfer learning finished:\nSeed {seed}, val loss {min_val_loss:.6f} at epoch {best_epoch}')

    # Salvare curbe de antrenare
    # plot_history(train_history, validation_history, num_epochs, ckpt_dir, seed)

    return best_ckpt_info


def train_epoch(policy, datafetch, optimizer, scaler, device, config):
    policy.train()
    epoch_loss = 0
    num_steps = len(datafetch)
    all_metrics = {}

    pbar = tqdm(total=num_steps, desc="Training")
    batch = datafetch.next()

    while batch is not None:
        # Forward pass
        with torch.cuda.amp.autocast(enabled=config.get('use_mixed_precision', False)):
            forward_dict = policy(batch['input_frame_tcp_normalized'],
                                  batch['input_frame_list'],
                                  batch['target_frame_tcp_normalized'],
                                  batch['padding_mask'])
            loss = forward_dict['loss']
            kl = forward_dict['kl']
            l1 = forward_dict['l1']

        # Backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        # Logging
        epoch_loss += loss.item()
        pbar.set_postfix({"loss": loss.item()})
        wandb.log({"train_iteration_loss": loss.item(), "MAE_loss": l1.item(), "KL_loss": kl.item()})

        # Accumulate all metrics
        for key, value in forward_dict.items():
            if key not in all_metrics:
                all_metrics[key] = []
            all_metrics[key].append(value.item() if isinstance(value, torch.Tensor) else value)

        pbar.update(1)
        batch = datafetch.next()

    pbar.close()

    # Calculate average for all metrics
    avg_metrics = {f"train_{key}": np.mean(values) for key, values in all_metrics.items()}

    return epoch_loss / num_steps, avg_metrics


def validate(policy, datafetch, device):
    policy.eval()
    total_loss = 0
    num_batches = len(datafetch)
    all_metrics = {}

    pbar = tqdm(total=num_batches, desc="Validating")
    batch = datafetch.next()

    with torch.inference_mode():
        while batch is not None:
            # Forward pass
            forward_dict = policy(batch['input_frame_tcp_normalized'],
                                  batch['input_frame_list'],
                                  batch['target_frame_tcp_normalized'],
                                  batch['padding_mask'])

            # Generate actions
            actions = policy(batch['input_frame_tcp_normalized'],
                             batch['input_frame_list'])

            loss = forward_dict['loss']
            total_loss += loss.item()

            pbar.set_postfix({"loss": loss.item()})
            wandb.log({"val_iteration_loss": loss.item(), "val_actions": actions})

            # Accumulate all metrics
            for key, value in forward_dict.items():
                if key not in all_metrics:
                    all_metrics[key] = []
                all_metrics[key].append(value.item() if isinstance(value, torch.Tensor) else value)

            pbar.update(1)
            batch = datafetch.next()

    pbar.close()

    # Calculate average for all metrics
    avg_metrics = {f"val_{key}": np.mean(values) for key, values in all_metrics.items()}

    return total_loss / num_batches, avg_metrics


def save_checkpoint(policy, epoch, seed, ckpt_dir, state_dict=None):
    if state_dict is None:
        state_dict = policy.state_dict()
    ckpt_path = os.path.join(ckpt_dir, f'policy_epoch_{epoch}_seed_{seed}.ckpt')
    torch.save(state_dict, ckpt_path)


def print_epoch_time(start, end, epoch):
    elapsed_time = timedelta(seconds=end - start)
    hours, remainder = divmod(elapsed_time.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f'Time spent on epoch {epoch}: {hours} hours, {minutes} minutes, and {seconds:.2f} seconds')


def plot_history(train_history, validation_history, num_epochs, ckpt_dir, seed):
    # save training curves
    plot_path = os.path.join(ckpt_dir, f'train_val_loss_seed_{seed}.png')
    plt.close('all')
    plt.figure().set_size_inches(12, 10)
    train_values = [summary['loss'] for summary in train_history]
    val_values = [summary['loss'] for summary in validation_history]
    plt.plot(np.linspace(0, num_epochs - 1, len(train_history)), train_values, label='train')
    plt.plot(np.linspace(0, num_epochs - 1, len(validation_history)), val_values, label='validation')
    plt.grid(True)
    plt.tight_layout()
    plt.legend()
    plt.title('Loss')
    plt.savefig(plot_path, dpi=400)
    np.save(os.path.join(ckpt_dir, f'train_val_{seed}.npy'), train_history)
    np.save(os.path.join(ckpt_dir, f'validation_val_{seed}.npy'), validation_history)
    print(f'Saved plots to {ckpt_dir}')


def visualize_activations(policy, input_data):
    activations = {}

    def hook_fn(name):
        def hook(module, input, output):
            activations[name] = output.detach()

        return hook

    hooks = []

    # Attach hooks to relevant parts of the model
    _, _, model = policy
    for name, module in model.named_parameters():
        if module.requires_grad:
            # print(name, module.grad)
            hooks.append(module.register_forward_hook(hook_fn(name)))

    # Prepare input data
    qpos = input_data['input_frame_tcp_normalized']
    image = input_data['input_frame_list']

    # Forward pass
    with torch.no_grad():
        policy.model(qpos, image, env_state=None)

    for hook in hooks:
        hook.remove()

    os.makedirs("./activations", exist_ok=True)

    wandb_images = []
    for name, activation in activations.items():
        if len(activation.shape) == 4:  # For convolutional layers
            plt.figure(figsize=(10, 5))
            plt.imshow(activation[0].sum(dim=0).cpu().numpy())
            plt.title(f"Activation: {name}")
            plt.colorbar()
            plt.savefig(f"./activations/{name}.png")
            plt.close()
            wandb_images.append(wandb.Image(f"./activations/{name}.png"))
        elif len(activation.shape) == 3:  # For transformer layers
            plt.figure(figsize=(10, 5))
            plt.imshow(activation[0].cpu().numpy(), aspect='auto')
            plt.title(f"Activation: {name}")
            plt.colorbar()
            plt.savefig(f"./activations/{name}.png")
            plt.close()
            wandb_images.append(wandb.Image(f"./activations/{name}.png"))
        elif len(activation.shape) == 2:  # For linear layers
            plt.figure(figsize=(10, 5))
            plt.imshow(activation.cpu().numpy(), aspect='auto')
            plt.title(f"Activation: {name}")
            plt.colorbar()
            plt.savefig(f"./activations/{name}.png")
            plt.close()
            wandb_images.append(wandb.Image(f"./activations/{name}.png"))

    wandb.log({"activations": wandb_images})


if __name__ == '__main__':
    start_time = time.perf_counter()
    isDebug = False
    ckpt_dir = r"logs\test_only"
    dataset_root = r"E:\Licentza\RH20T\UR5"
    task_name = "task_0008"
    batch_size = 24
    seed = 2001
    num_epoch = 6
    save_epoch = 5
    lr = 1e-5

    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_dir', action='store', type=str, help='ckpt_dir', default=ckpt_dir, required=isDebug)
    parser.add_argument('--dataset_root', action='store', type=str, help='dataset_root', default=dataset_root,
                        required=isDebug)
    parser.add_argument('--task_name', action='store', type=str, help='task_name', default=task_name, required=isDebug)
    parser.add_argument('--batch_size', action='store', type=int, help='batch_size', default=batch_size,
                        required=isDebug)
    parser.add_argument('--seed', action='store', type=int, help='seed', default=seed, required=isDebug)
    parser.add_argument('--num_epochs', action='store', type=int, help='num_epochs', default=num_epoch,
                        required=isDebug)
    parser.add_argument('--save_epoch', action='store', type=int, help='save frequency (epoch)', default=save_epoch,
                        required=False)
    parser.add_argument('--lr', action='store', type=float, help='lr', default=lr, required=isDebug)
    parser.add_argument('--resume_ckpt', action='store', type=str, help='checkpoint to resume training', default=None,
                        required=False)

    # for ACT
    kl_weight = 10
    chunk_size = 20
    hidden_dim = 512
    dim_feedforward = 3200

    parser.add_argument('--kl_weight', action='store', type=int, help='KL Weight', default=kl_weight, required=False)
    parser.add_argument('--chunk_size', action='store', type=int, help='chunk_size', default=chunk_size, required=False)
    parser.add_argument('--hidden_dim', action='store', type=int, help='hidden_dim', default=hidden_dim, required=False)
    parser.add_argument('--dim_feedforward', action='store', type=int, help='dim_feedforward', default=dim_feedforward,
                        required=False)

    pos_emb_method = 'fourier'
    max_pos_emb = 2048  # RotaryPositionEmbedding
    fourier_scale = 10  # FourierFeaturePositionEncoding

    parser.add_argument('--pos_emb_method', action='store', type=str, help='KL Weight', default=pos_emb_method, required=False)
    parser.add_argument('--max_position_embeddings', action='store', type=int, help='chunk_size', default=max_pos_emb, required=False)
    parser.add_argument('--fourier_scale', action='store', type=int, help='hidden_dim', default=fourier_scale, required=False)

    main(vars(parser.parse_args()))

    end_time = time.perf_counter()
    elapsed_time = timedelta(seconds=end_time - start_time)

    hours, remainder = divmod(elapsed_time.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    print("******************************************************************************")
    print(f'Total time: {hours}h {minutes}m {seconds}s')
    print("******************************************************************************")
