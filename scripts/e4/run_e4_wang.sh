#!/bin/bash
# Wang2026 pre 患手 MI vs 静息（n=24）全套：std / broad / B 主干 + CSP / FBCSP
cd /home/user_lyh/python_project/EEGBCI-SEF
PY=/home/opt/anaconda/envs/torch/bin/python
$PY scripts/e4/e4a_broadband_veto.py --dataset wang --arm std
echo "WANG_STD_DONE"
$PY scripts/e4/e4a_broadband_veto.py --dataset wang --arm broad
echo "WANG_BROAD_DONE"
$PY scripts/e4/e4e_step2_factorial.py --dataset wang --arm B
echo "WANG_B_DONE"
$PY scripts/e4/e4b_csp_fbcsp.py --dataset wang
echo "WANG_CSP_FBCSP_DONE"
