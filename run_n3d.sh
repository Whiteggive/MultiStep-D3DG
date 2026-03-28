gpu=0
exp_name=n3d
data_pre=./dataset/N3D
datetime=`date +%Y%m%d_%H%M%S_%N |cut -b1-20`
scene='sear_steak cut_roasted_beef coffee_martini cook_spinach flame_salmon_1 flame_steak'

for i in $scene
do
    CUDA_VISIBLE_DEVICES=$gpu python train.py -s $data_pre/${data} -m output/$exp_name/$datetime/$data --eval --configs arguments/$exp_name/${data}.py
done