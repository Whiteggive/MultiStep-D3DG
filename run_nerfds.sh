gpu=0
data_pre=./datasets/NeRF-DS
exp_name=nerfds
datetime=`date +%Y%m%d_%H%M%S_%N |cut -b1-20`
scene='as sieve basin cup bell press plate'

for data in $scene
do
    CUDA_VISIBLE_DEVICES=$gpu python train.py -s ${data_pre}/${data}_novel_view/ -m output/$exp_name/$datetime/$data --configs arguments/$exp_name/${data}.py --eval
    CUDA_VISIBLE_DEVICES=$gpu python render.py -m output/$exp_name/$data --mode render
done