#!/bin/bash
# E4 多数据集扩展：HS 慢性卒中（ses-01，n=14）B 主干条件
cd /home/user_lyh/python_project/EEGBCI-SEF
PY=/home/opt/anaconda/envs/torch/bin/python
$PY scripts/e4/e4e_step2_factorial.py --dataset hs --arm B
echo "HS_B_DONE"
