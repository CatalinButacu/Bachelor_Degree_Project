@echo off

echo Script is starting...


REM Change directory to D:\Facultate\Diploma
cd /d D:\Facultate\Diploma

REM Debug: Display the current directory and list files
echo Current directory: %cd%
echo Listing contents of logs\v1.0_rbg_only\
dir logs\v1.0_rbg_only\

REM Command 0 - Grab the block and place it at the designated location
REM echo 1st task has started...
REM python train.py --task_name task_0008 --ckpt_dir logs\v1.0_rbg_only\iter1.0 --dataset_root E:\Licentza\RH20T\UR5 --batch_size 24 --seed 2001 --num_epoch 6 --save_epoch 5 --lr 1e-5 --resume_ckpt logs\v1.0_rbg_only\iter0.3\policy_best_adding_depth.ckpt --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
REM echo 1st task has finished with succes

REM Command 1 - Pour the water from one cup into another empty cup
echo 2nd task has started...
python train.py --task_name task_0039 --ckpt_dir logs\v1.0_rbg_only\iter1.1 --dataset_root E:\Licentza\RH20T\UR5 --batch_size 24 --seed 2001 --num_epoch 6 --save_epoch 5 --lr 1e-5 --resume_ckpt logs\v1.0_rbg_only\iter1.0\policy_best_adding_depth.ckpt --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo 2nd task has  finished with succes

REM Command 2 - Build with small Lego blocks for the nth time with n blocks
echo 3rd task has started...
python train.py --task_name task_0065 --ckpt_dir logs\v1.0_rbg_only\iter1.2 --dataset_root E:\Licentza\RH20T\UR5 --batch_size 24 --seed 2001 --num_epoch 6 --save_epoch 5 --lr 1e-5 --resume_ckpt logs\v1.0_rbg_only\iter1.1\policy_best_adding_depth.ckpt --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo 3rd task has  finished with succes

REM Command 3 - Install the light bulb by rotating it
echo 4th task has started...
python train.py --task_name task_0120 --ckpt_dir logs\v1.0_rbg_only\iter1.3 --dataset_root E:\Licentza\RH20T\UR5 --batch_size 24 --seed 2001 --num_epoch 6 --save_epoch 5 --lr 1e-5 --resume_ckpt logs\v1.0_rbg_only\iter1.2\policy_best_adding_depth.ckpt --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo 4th task has finished with succes


echo All commands finished!!

pause