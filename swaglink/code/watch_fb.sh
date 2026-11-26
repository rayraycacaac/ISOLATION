cd /root/autodl-tmp/ISOLATION/swaglink/code
while [ ! -f data/backbone_rl_Facebook.pth ]; do sleep 60; done
prev=-1
while true; do
  cur=$(stat -c%s data/backbone_rl_Facebook.pth)
  if [ "$cur" = "$prev" ]; then break; fi
  prev=$cur
  sleep 10
done
pkill -f "rl_main.py --dataset Facebook"
sleep 5
nohup /root/miniconda3/bin/python rl_main.py --dataset Facebook --episodes 500 --budget 200 --cand-m 64 --train-envs 150 --mask-ft-epochs 3 > run_fb_v2.log 2>&1 &
echo FB_RELAUNCHED_WITH_NEW_CODE
