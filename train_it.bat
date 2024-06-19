@echo off

echo Script is strating...

REM Command 0
python train.py --task_name task_0008 --ckpt_dir logs/v1.0_rbg_only/iter0.0 --dataset_root E:\Licentza\RH20T\UR5 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo task_0008 finished with succes

REM Command 1
python train.py --task_name task_0026 --ckpt_dir logs/v1.0_rbg_only/iter0.1 --dataset_root E:\Licentza\RH20T\UR5 --resume_ckpt logs/v1.0_rbg_only/iter0.0 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo task_0026 finished with succes

REM Command 2
python train.py --task_name task_0035 --ckpt_dir logs/v1.0_rbg_only/iter0.2 --dataset_root E:\Licentza\RH20T\UR5 --resume_ckpt logs/v1.0_rbg_only/iter0.1 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo task_0035 finished with succes

REM Command 3
python train.py --task_name task_0039 --ckpt_dir logs/v1.0_rbg_only/iter0.3 --dataset_root E:\Licentza\RH20T\UR5 --resume_ckpt logs/v1.0_rbg_only/iter0.2 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo task_0039 finished with succes

REM Command 4
python train.py --task_name task_0041 --ckpt_dir logs/v1.0_rbg_only/iter0.4 --dataset_root E:\Licentza\RH20T\UR5 --resume_ckpt logs/v1.0_rbg_only/iter0.3 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo task_0041 finished with succes

REM Command 5
python train.py --task_name task_0044 --ckpt_dir logs/v1.0_rbg_only/iter0.5 --dataset_root E:\Licentza\RH20T\UR5 --resume_ckpt logs/v1.0_rbg_only/iter0.4 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo task_0065 finished with succes

REM Command 6
python train.py --task_name task_0065 --ckpt_dir logs/v1.0_rbg_only/iter0.6 --dataset_root E:\Licentza\RH20T\UR5 --resume_ckpt logs/v1.0_rbg_only/iter0.5 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo task_0065 finished with succes

REM Command 7
python train.py --task_name task_0088 --ckpt_dir logs/v1.0_rbg_only/iter0.7 --dataset_root E:\Licentza\RH20T\UR5 --resume_ckpt logs/v1.0_rbg_only/iter0.6 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo task_0088 finished with succes

REM Command 8
python train.py --task_name task_0120 --ckpt_dir logs/v1.0_rbg_only/iter0.8 --dataset_root E:\Licentza\RH20T\UR5 --resume_ckpt logs/v1.0_rbg_only/iter0.7 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo task_0120 finished with succes

REM Command 9
python train.py --task_name task_0121 --ckpt_dir logs/v1.0_rbg_only/iter0.9 --dataset_root E:\Licentza\RH20T\UR5 --resume_ckpt logs/v1.0_rbg_only/iter0.8 --batch_size 24 --seed 2001 --num_epoch 1 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200
echo task_0121 finished with succes

echo All commands finished!!

pause