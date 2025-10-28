
===========Train===========
nohup python eva/codes/two_stage_profiling_tuning.py  --device_index 4 --DATASET sports  --STAGE2_ENABLE  --epochs 3 --batch_size 6 --STAGE1_NUM_VIRTUAL_TOKENS 2 --STAGE2_NUM_VIRTUAL_TOKENS 2 --LAST > train_sports_2_2.log 2>&1 &
===========Test===========
nohup python eva/codes/prompt_tuning_profile_test.py  --device_index 3 --DATASET steam  --STAGE1_NUM_VIRTUAL_TOKENS 2 --STAGE2_NUM_VIRTUAL_TOKENS 2 --LAST > test_steam_2_2.log 2>&1 &

nohup python eva/codes/two_stage_profiling_tuning.py  --device_index 7 --DATASET steam  --STAGE1_ENABLE --STAGE2_ENABLE  --epochs 5 --batch_size 2  > train_steam_20_20.log 2>&1 &