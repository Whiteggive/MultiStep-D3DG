gpu=0
data_pre=./dataset/D-NeRF

exp_name=dnerf
datetime=`date +%Y%m%d_%H%M%S_%N |cut -b1-20`
scene='jumpingjacks hellwarrior trex bouncingballs standup mutant hook'
for data in $scene
do
    CUDA_VISIBLE_DEVICES=$gpu python train.py -s ${data_pre}/${data}/ -m output/   $exp_name/$datetime/$data --eval --is_blender --iterations 80000 --configs arguments/$exp_name/${data}.py
    CUDA_VISIBLE_DEVICES=$gpu python render.py -m output/$exp_name/$data --mode render
done