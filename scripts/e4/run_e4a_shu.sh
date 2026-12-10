#!/bin/bash
# E4 多数据集扩展：SHU 健康人（ses-01 主口径，n=25）broad + std + B
cd /home/user_lyh/python_project/EEGBCI-SEF
PY=/home/opt/anaconda/envs/torch/bin/python
$PY scripts/e4/e4a_broadband_veto.py --dataset shu --arm broad
echo "SHU_BROAD_DONE"
$PY scripts/e4/e4a_broadband_veto.py --dataset shu --arm std
echo "SHU_STD_DONE"
$PY scripts/e4/e4e_step2_factorial.py --dataset shu --arm B
echo "SHU_B_DONE"
