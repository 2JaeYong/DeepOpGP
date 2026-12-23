#!/usr/bin/env bash
# Run one outer seed. Existing figure checkpoints are never overwritten.
set -euo pipefail

seed="$1"
gpu="$2"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

run_problem() {
    local problem="$1"
    local data_path="$2"
    local data_gp_args="$3"
    local ensemble_args="$4"
    local train_data_script="train_dataGP.py"
    if [[ "$problem" == "weather" ]]; then
        train_data_script="train_dataGP.py"
    fi
    local data_gp_name="uq_seed${seed}_dataGP"
    local ensemble_name="uq_seed${seed}_deeponet_ensemble"

    if [[ ! -f "results/${problem}/${data_gp_name}/final.bin" ]]; then
        conda run --no-capture-output -n operator_gp python "$train_data_script" "$data_gp_name" --folder "$problem" --seed "$seed" --gpu "$gpu" --is_dataGP --load_data_path "$data_path" $data_gp_args
    fi
    if [[ ! -f "results/${problem}/${ensemble_name}/ensemble_results.bin" ]]; then
        conda run --no-capture-output -n operator_gp python train_deeponet_ensemble.py "$ensemble_name" --folder "$problem" --seed "$seed" --gpu "$gpu" --load_data_path "$data_path" $ensemble_args
    fi
    if [[ ! -f "results/multiseed_uq/raw/${problem}_seed${seed}.pt" ]]; then
        conda run --no-capture-output -n operator_gp python scripts/evaluate_multiseed_uq.py --problem "$problem" --data "$data_path" --data-gp "results/${problem}/${data_gp_name}/final.bin" --deeponet "results/${problem}/${ensemble_name}/ensemble_results.bin" --output "results/multiseed_uq/raw/${problem}_seed${seed}.pt" --gpu "$gpu"
    fi
}

run_problem sincos data/data_sincos_extrapolation.pt \
    "--num_train 50 --num_test 100 --noise_level 5e-2 --epochs 1200 --lr 1e-1 --use_sche --step_size_sche 50 --lr_sche 0.75 --datagp_feature_model wno" \
    "--num_train 50 --num_test 100 --noise_level 5e-2 --epochs 5000 --lr 1e-2 --use_sche --step_size_sche 250 --lr_sche 0.9 --num_models 5"
run_problem burgers data/data_burgers_final.pt \
    "--num_train 200 --num_test 200 --noise_level 1e-2 --epochs 1200 --lr 1e-1 --use_sche --step_size_sche 50 --lr_sche 0.75 --datagp_feature_model wno" \
    "--num_train 200 --num_test 200 --noise_level 1e-2 --epochs 4000 --batch_size 20 --lr 1e-3 --use_sche --step_size_sche 400 --lr_sche 0.75 --branch_hidden 256 256 256 128 --trunk_hidden 256 256 256 128 --num_models 5"
run_problem VP data/data_VP_gridnormalize_highresol2.pt \
    "--num_train 50 --num_test 50 --noise_level 1e-2 --epochs 1200 --lr 1e-1 --use_sche --step_size_sche 50 --lr_sche 0.75 --datagp_feature_model wno" \
    "--num_train 50 --num_test 50 --noise_level 1e-2 --epochs 8000 --batch_size 5 --lr 1e-3 --use_sche --step_size_sche 400 --lr_sche 0.8 --branch_hidden 256 256 256 128 --trunk_hidden 256 256 256 128 --num_models 5"
run_problem weather data/data_weather_highresol3.pt \
    "--num_train 100 --num_test 100 --noise_level 0 --epochs 1200 --lr 1e-1 --use_sche --step_size_sche 50 --lr_sche 0.75 --datagp_feature_model wno" \
    "--num_train 100 --num_test 100 --noise_level 0 --epochs 5000 --batch_size 20 --lr 1e-3 --use_sche --step_size_sche 250 --lr_sche 0.8 --weight_decay 1e-4 --num_models 5"
