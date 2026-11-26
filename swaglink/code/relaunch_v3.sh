cd /root/autodl-tmp/ISOLATION/swaglink/code
rm -f data/backbone_rl_Facebook_b200_masked.pth
rm -f data/backbone_rl_Jazz_b20_masked.pth data/keynode_selector_Jazz_b20.pth data/rl_results_Jazz_b20.json
setsid nohup /root/miniconda3/bin/python rl_main.py --dataset Facebook --episodes 500 --budget 200 --cand-m 64 --train-envs 150 --mask-ft-epochs 4 > run_fb_v3.log 2>&1 < /dev/null &
sleep 3
setsid nohup /root/miniconda3/bin/python rl_main.py --dataset Jazz --budget 20 --episodes 800 --cand-m 32 --mask-ft-epochs 8 > run_jazz_v3.log 2>&1 < /dev/null &
sleep 3
pgrep -af rl_main.py
