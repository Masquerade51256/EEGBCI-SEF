#!/bin/bash
# HEFMI-ICH 脑出血卒中 左右手 MI（n=20）全套：std / broad / B 主干 + CSP / FBCSP
cd /home/user_lyh/python_project/EEGBCI-SEF
PY=/home/opt/anaconda/envs/torch/bin/python
$PY scripts/e4/e4a_broadband_veto.py --dataset hefmi --arm std
echo "HEFMI_STD_DONE"
$PY scripts/e4/e4a_broadband_veto.py --dataset hefmi --arm broad
echo "HEFMI_BROAD_DONE"
$PY scripts/e4/e4e_step2_factorial.py --dataset hefmi --arm B
echo "HEFMI_B_DONE"
$PY scripts/e4/e4b_csp_fbcsp.py --dataset hefmi
echo "HEFMI_CSP_FBCSP_DONE"
