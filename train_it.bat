@echo off

REM Command 1
python train.py --task_name task_0020 --ckpt_dir logs/v1.0_rbg_only/iter1.1_task_0020 --dataset_root E:\Licentza\RH20T\UR5 --batch_size 24 --seed 2001 --num_epoch 3 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200

REM Command 2
python train.py --task_name task_0008 --ckpt_dir logs/v1.0_rbg_only/iter1.2_task_0008 --dataset_root E:\Licentza\RH20T\UR5 --ckpt_dir logs/v1.0_rbg_only/iter1.1_task_0020 --batch_size 24 --seed 2001 --num_epoch 3 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200

REM Command 3
python train.py --task_name task_0048 --ckpt_dir logs/v1.0_rbg_only/iter1.3_task_0048 --dataset_root E:\Licentza\RH20T\UR5 --ckpt_dir logs/v1.0_rbg_only/iter1.2_task_0008 --batch_size 24 --seed 2001 --num_epoch 3 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200

REM Command 4
python train.py --task_name task_0012 --ckpt_dir logs/v1.0_rbg_only/iter1.4_task_0012 --dataset_root E:\Licentza\RH20T\UR5 --ckpt_dir logs/v1.0_rbg_only/iter1.3_task_0048 --batch_size 24 --seed 2001 --num_epoch 3 --save_epoch 5 --lr 1e-5 --kl_weight 10 --chunk_size 20 --hidden_dim 512 --dim_feedforward 3200

pause
