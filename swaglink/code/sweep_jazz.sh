cd /root/autodl-tmp/ISOLATION/swaglink/code
# wait for jazz v2 to finish, then normalize artifact names to budget-tagged convention
while pgrep -f "rl_main.py --dataset Jazz" > /dev/null; do sleep 60; done
[ -f data/backbone_rl_Jazz_masked.pth ] && mv data/backbone_rl_Jazz_masked.pth data/backbone_rl_Jazz_b20_masked.pth
[ -f data/keynode_selector_Jazz.pth ] && mv data/keynode_selector_Jazz.pth data/keynode_selector_Jazz_b20.pth
[ -f data/rl_results_Jazz.json ] && mv data/rl_results_Jazz.json data/rl_results_Jazz_b20.json
for b in 10 40; do
  /root/miniconda3/bin/python rl_main.py --dataset Jazz --budget $b --episodes 600 --cand-m 32 > run_jazz_b${b}.log 2>&1
done
echo SWEEP_DONE
