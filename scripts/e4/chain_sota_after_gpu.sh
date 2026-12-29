#!/bin/bash
# 守候：等当前 e4a/e4e 深度训练完成后，自动跑六个 SOTA 基线
cd /home/user_lyh/python_project/EEGBCI-SEF
PY=/home/opt/anaconda/envs/torch/bin/python
while true; do
    N=$(ps -eo cmd | grep -E "python .*scripts/e4/(e4a_broadband_veto|e4e_step2_factorial)\.py" | grep -v grep | wc -l)
    if [ "$N" -eq 0 ]; then
        break
    fi
    sleep 60
done
$PY scripts/e4/e4c_sota_baselines.py --datasets xw,bcic4,hs > sota_group1.log 2>&1 &
P1=$!
$PY scripts/e4/e4c_sota_baselines.py --datasets wang,hefmi > sota_group2.log 2>&1 &
P2=$!
wait $P1 $P2
echo "ALL_SOTA_DONE"
