echo 1st task has started...
python train.py --task_name task_0008 ^
    --ckpt_dir logs\v1.0_rbg_only ^
    --dataset_root E:\Licentza\RH20T\UR5 ^
    --batch_size 24 ^
    --seed 2001 ^
    --num_epoch 10 ^
    --save_epoch 1 ^
    --lr 1e-5 ^
    --resume_ckpt logs\v1.0_rbg_only\policy_best.ckpt ^
    --kl_weight 10 ^
    --chunk_size 20 ^
    --hidden_dim 512 ^
    --dim_feedforward 3200
echo 1st task has finished with succes


echo 2nd task has started...
python train.py --task_name task_0039 ^
    --ckpt_dir logs\v1.0_rbg_only ^
    --dataset_root E:\Licentza\RH20T\UR5 ^
    --batch_size 24 ^
    --seed 2001 ^
    --num_epoch 10 ^
    --save_epoch 1 ^
    --lr 1e-5 ^
    --resume_ckpt logs\v1.0_rbg_only\policy_best.ckpt ^
    --kl_weight 10 ^
    --chunk_size 20 ^
    --hidden_dim 512 ^
    --dim_feedforward 3200
echo 2nd task has finished with succes



echo 3rd task has started...
python train.py --task_name task_0065 ^
    --ckpt_dir logs\v1.0_rbg_only ^
    --dataset_root E:\Licentza\RH20T\UR5 ^
    --batch_size 24 ^
    --seed 2001 ^
    --num_epoch 10 ^
    --save_epoch 1 ^
    --lr 1e-5 ^
    --resume_ckpt logs\v1.0_rbg_only\policy_best.ckpt ^
    --kl_weight 10 ^
    --chunk_size 20 ^
    --hidden_dim 512 ^
    --dim_feedforward 3200
echo 3rd task has finished with succes



echo 4th task has started...
python train.py --task_name task_0120 ^
    --ckpt_dir logs\v1.0_rbg_only ^
    --dataset_root E:\Licentza\RH20T\UR5 ^
    --batch_size 24 ^
    --seed 2001 ^
    --num_epoch 10 ^
    --save_epoch 1 ^
    --lr 1e-5 ^
    --resume_ckpt logs\v1.0_rbg_only\policy_best.ckpt ^
    --kl_weight 10 ^
    --chunk_size 20 ^
    --hidden_dim 512 ^
    --dim_feedforward 3200
@pause