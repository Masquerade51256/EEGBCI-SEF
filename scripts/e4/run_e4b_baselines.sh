#!/bin/bash
# E4 基线块：四个数据集 CSP + FBCSP（被试内 5 折 × 3 seeds）
cd /home/user_lyh/python_project/EEGBCI-SEF
PY=/home/opt/anaconda/envs/torch/bin/python
for ds in xw hs shu physio; do
    $PY scripts/e4/e4b_csp_fbcsp.py --dataset $ds
    echo "${ds^^}_BASELINE_DONE"
done
