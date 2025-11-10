
===========Train===========

# game
nohup python eva/codes/two_stage_profiling_tuning.py  --device_index 5 --DATASET game   --STAGE2_ENABLE  --epochs 3 --batch_size_stage1 2 --batch_size_stage2 2 --seed 10 --history_len 5 > train_game_20_20.log 2>&1 &

nohup python eva/codes/two_stage_profiling_tuning.py  --device_index 5 --base_model_name Qwen/Qwen2-1.5B-Instruct --DATASET game   --STAGE1_ENABLE --STAGE2_ENABLE  --epochs 3 --batch_size_stage1 2 --batch_size_stage2 2 --seed 3 --history_len 5    > train_game_20_20_qwen.log 2>&1 &


# movie
nohup python eva/codes/two_stage_profiling_tuning.py  --device_index 6 --DATASET movie  --STAGE1_ENABLE --STAGE2_ENABLE  --epochs 3 --batch_size_stage1 2 --batch_size_stage2 2 --seed 7 --history_len 10 > train_movie_20_20.log 2>&1 &

nohup python eva/codes/two_stage_profiling_tuning.py  --device_index 4 --base_model_name Qwen/Qwen2-1.5B-Instruct --DATASET movie   --STAGE1_ENABLE --STAGE2_ENABLE  --epochs 3 --batch_size_stage1 2 --batch_size_stage2 2 --seed 11 --history_len 10    > train_movie_20_20_qwen.log 2>&1 &

#sports
nohup python eva/codes/two_stage_profiling_tuning.py  --device_index 7 --DATASET sports   --STAGE2_ENABLE  --epochs 3 --batch_size_stage1 2 --batch_size_stage2 2 --seed 0 --history_len 10 > train_sports_20_20.log 2>&1 &

# game
nohup python eva/codes/two_stage_profiling_tuning.py  --device_index 5 --DATASET game   --STAGE2_ENABLE  --epochs 3 --batch_size_stage1 2 --batch_size_stage2 2 --seed 10 --history_len 5 > train_game_20_20.log 2>&1 &
# movie
nohup python eva/codes/two_stage_profiling_tuning.py  --device_index 6 --DATASET movie  --STAGE1_ENABLE --STAGE2_ENABLE  --epochs 3 --batch_size_stage1 2 --batch_size_stage2 2 --seed 7 --history_len 5 > train_movie_20_20.log 2>&1 &
#sports
# llama
nohup python eva/codes/two_stage_profiling_tuning.py  --device_index 7 --base_model_name meta-llama/Llama-3.1-8B-Instruct --DATASET sports   --STAGE2_ENABLE  --epochs 3 --batch_size_stage1 2 --batch_size_stage2 2 --seed 0 --history_len 10 > train_sports_20_20.log 2>&1 &
#qwen
nohup python eva/codes/two_stage_profiling_tuning.py  --device_index 7 --base_model_name Qwen/Qwen2-1.5B-Instruct --DATASET sports   --STAGE1_ENABLE --STAGE2_ENABLE  --epochs 3 --batch_size_stage1 2 --batch_size_stage2 2 --seed 0 --history_len 10    > train_sports_20_20_qwen.log 2>&1 &
#phi
nohup python eva/codes/two_stage_profiling_tuning.py  --device_index 4 --base_model_name microsoft/Phi-4-mini-instruct --DATASET sports   --STAGE1_ENABLE --STAGE2_ENABLE  --epochs 3 --batch_size_stage1 4 --batch_size_stage2 4 --seed 5 --history_len 10 --STAGE1_NUM_VIRTUAL_TOKENS 20 --STAGE2_NUM_VIRTUAL_TOKENS 20 > train_sports_20_20_phi_5.log 2>&1 &

===========Test===========
#game
nohup python eva/codes/two_stage_profiling_tuning_test.py  --device_index 5 --DATASET game  --seed 10 --history_len 5 --base_model_name meta-llama/Llama-3.2-1B-Instruct  > test_game_20_20.log 2>&1 &

nohup python eva/codes/two_stage_profiling_tuning_test.py  --device_index 5 --DATASET game  --seed 3 --history_len 5 --base_model_name Qwen/Qwen2-1.5B-Instruct  > test_game_20_20_qwen.log 2>&1 &

# movie
nohup python eva/codes/two_stage_profiling_tuning_test.py  --device_index 6 --DATASET movie  --seed 7 --history_len 10 --base_model_name meta-llama/Llama-3.2-1B-Instruct  > test_movie_20_20.log 2>&1 &

nohup python eva/codes/two_stage_profiling_tuning_test.py  --device_index 6 --DATASET movie  --seed 11 --history_len 10 --base_model_name Qwen/Qwen2-1.5B-Instruct  > test_movie_20_20_qwen.log 2>&1 &

#sports
nohup python eva/codes/two_stage_profiling_tuning_test.py  --device_index 7 --DATASET sports  --seed 0 --history_len 10 --base_model_name meta-llama/Llama-3.2-1B-Instruct  > test_sports_20_20.log 2>&1 &

nohup python eva/codes/two_stage_profiling_tuning_test.py  --device_index 7 --DATASET sports  --seed 0 --history_len 10 --base_model_name Qwen/Qwen2-1.5B-Instruct  > test_sports_20_20_qwen.log 2>&1 &

# profile
#game
nohup python eva/codes/profile_quality.py  --device_index 5 --DATASET game  --seed 10 --history_len 5 --base_model_name meta-llama/Llama-3.2-1B-Instruct --max_iter 1 > test_game_20_20_profile.log 2>&1 &

nohup python eva/codes/profile_quality.py  --device_index 5 --DATASET game  --seed 3 --history_len 5 --base_model_name Qwen/Qwen2-1.5B-Instruct  > test_game_20_20_qwen_profile.log 2>&1 &
# movie
nohup python eva/codes/profile_quality.py  --device_index 6 --DATASET movie  --seed 7 --history_len 10 --base_model_name meta-llama/Llama-3.2-1B-Instruct  > test_movie_20_20_profile.log 2>&1 &

nohup python eva/codes/profile_quality.py  --device_index 6 --DATASET movie  --seed 11 --history_len 10 --base_model_name Qwen/Qwen2-1.5B-Instruct  > test_movie_20_20_qwen_profile.log 2>&1 &

#sports
nohup python eva/codes/profile_quality.py  --device_index 7 --DATASET sports  --seed 0 --history_len 10 --base_model_name meta-llama/Llama-3.2-1B-Instruct  > test_sports_20_20_profile.log 2>&1 &

nohup python eva/codes/profile_quality.py  --device_index 7 --DATASET sports  --seed 0 --history_len 10 --base_model_name Qwen/Qwen2-1.5B-Instruct  > test_sports_20_20_qwen_profile.log 2>&1 &