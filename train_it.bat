@echo off

echo Script is starting...


REM Change directory to D:\Facultate\Diploma
cd /d D:\Facultate\Diploma

REM Debug: Display the current directory and list files
echo Current directory: %cd%
echo Listing contents of logs\v1.0_rbg_only\
dir logs\v1.0_rbg_only\

REM Command 0 - Grab the block and place it at the designated location
REM python train.py --task_name task_0008 --ckpt_dir logs\v1.0_rbg_only\iter0.0 --dataset_root E:\Licentza\RH20T\UR5 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --resume_ckpt logs\v1.0_rbg_only\iter0.0\policy_best_adding_depth.ckpt --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
REM echo task_0008 finished with succes

REM Command 1 - Pour the water from one cup into another empty cup
python train.py --task_name task_0039 --ckpt_dir logs\v1.0_rbg_only\iter0.1 --dataset_root E:\Licentza\RH20T\UR5 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --resume_ckpt logs\v1.0_rbg_only\iter0.0\policy_best_adding_depth.ckpt --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo task_0039 finished with succes

REM Command 2 - Build with small Lego blocks for the nth time with n blocks
python train.py --task_name task_0065 --ckpt_dir logs\v1.0_rbg_only\iter0.2 --dataset_root E:\Licentza\RH20T\UR5 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --resume_ckpt logs\v1.0_rbg_only\iter0.1\policy_best_adding_depth.ckpt --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo task_0065 finished with succes

REM Command 3 - Install the light bulb by rotating it
python train.py --task_name task_0120 --ckpt_dir logs\v1.0_rbg_only\iter0.3 --dataset_root E:\Licentza\RH20T\UR5 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --resume_ckpt logs\v1.0_rbg_only\iter0.2\policy_best_adding_depth.ckpt --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo task_0120 finished with succes


echo All commands finished!!

pause