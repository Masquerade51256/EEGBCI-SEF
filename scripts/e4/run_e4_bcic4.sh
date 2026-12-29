#!/bin/bash
# BCIC-IV 2a 四分类全套：std / broad / B 主干 + CSP / FBCSP
cd /home/user_lyh/python_project/EEGBCI-SEF
PY=/home/opt/anaconda/envs/torch/bin/python
$PY scripts/e4/e4a_broadband_veto.py --dataset bcic4 --arm std
echo "BCIC4_STD_DONE"
$PY scripts/e4/e4a_broadband_veto.py --dataset bcic4 --arm broad
echo "BCIC4_BROAD_DONE"
$PY scripts/e4/e4e_step2_factorial.py --dataset bcic4 --arm B
echo "BCIC4_B_DONE"
$PY scripts/e4/e4b_csp_fbcsp.py --dataset bcic4
echo "BCIC4_CSP_FBCSP_DONE"
