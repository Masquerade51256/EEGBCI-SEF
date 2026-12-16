#!/bin/bash
# E4 多数据集扩展：PhysioNetMI 健康人（n=104，排除 5 异常注释被试）broad + std + B
cd /home/user_lyh/python_project/EEGBCI-SEF
PY=/home/opt/anaconda/envs/torch/bin/python
$PY scripts/e4/e4a_broadband_veto.py --dataset physio --arm broad
echo "PHYSIO_BROAD_DONE"
$PY scripts/e4/e4a_broadband_veto.py --dataset physio --arm std
echo "PHYSIO_STD_DONE"
$PY scripts/e4/e4e_step2_factorial.py --dataset physio --arm B
echo "PHYSIO_B_DONE"
