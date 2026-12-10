#!/bin/bash
# E4 多数据集扩展：HS 慢性卒中（ses-01 主口径，n=14）std + broad 双臂
cd /home/user_lyh/python_project/EEGBCI-SEF
PY=/home/opt/anaconda/envs/torch/bin/python
$PY scripts/e4/e4a_broadband_veto.py --dataset hs --arm broad
echo "HS_BROAD_DONE"
$PY scripts/e4/e4a_broadband_veto.py --dataset hs --arm std
echo "HS_STD_DONE"
