@echo off

echo Script is starting...


REM Change directory to project root
cd /d D:\Facultate\Diploma

REM Command 0 - Grab the block and place it at the designated location
echo 1st task has started...
python train.py --task_name task_0008 ^
    --ckpt_dir logs\v4.0_all_combined ^
    --dataset_root E:\Licentza\RH20T\UR5 ^
    --batch_size 24 ^
    --seed 2001 ^
    --num_epoch 10 ^
    --save_epoch 1 ^
    --lr 1e-5 ^
    --resume_ckpt logs\v4.0_all_combined\policy_best.ckpt ^
    --kl_weight 10 ^
    --chunk_size 20 ^
    --hidden_dim 512 ^
    --dim_feedforward 3200
echo 1st task has finished with succes

REM Command 1 - Pour the water from one cup into another empty cup
echo 2nd task has started...
python train.py --task_name task_0008 ^
    --ckpt_dir logs\v4.0_all_combined ^
    --dataset_root E:\Licentza\RH20T\UR5 ^
    --batch_size 24 ^
    --seed 2001 ^
    --num_epoch 10 ^
    --save_epoch 1 ^
    --lr 1e-5 ^
    --resume_ckpt logs\v4.0_all_combined\policy_best.ckpt ^
    --kl_weight 10 ^
    --chunk_size 20 ^
    --hidden_dim 512 ^
    --dim_feedforward 3200

echo 2nd task has finished with succes

REM Command 2 - Build with small Lego blocks for the nth time with n blocks
echo 3rd task has started...
python train.py --task_name task_0065 ^
    --ckpt_dir logs\v4.0_all_combined ^
    --dataset_root E:\Licentza\RH20T\UR5 ^
    --batch_size 24 ^
    --seed 2001 ^
    --num_epoch 10 ^
    --save_epoch 1 ^
    --lr 1e-5 ^
    --resume_ckpt logs\v4.0_all_combined\policy_best.ckpt ^
    --kl_weight 10 ^
    --chunk_size 20 ^
    --hidden_dim 512 ^
    --dim_feedforward 3200
echo 3rd task has  finished with succes

REM Command 3 - Install the light bulb by rotating it
echo 4th task has started...
python train.py --task_name task_0120 ^
    --ckpt_dir logs\v4.0_all_combined ^
    --dataset_root E:\Licentza\RH20T\UR5 ^
    --batch_size 24 ^
    --seed 2001 ^
    --num_epoch 10 ^
    --save_epoch 1 ^
    --lr 1e-5 ^
    --resume_ckpt logs\v4.0_all_combined\policy_best.ckpt ^
    --kl_weight 10 ^
    --chunk_size 20 ^
    --hidden_dim 512 ^
    --dim_feedforward 3200
echo 4th task has finished with succes

echo All commands finished!!
pause