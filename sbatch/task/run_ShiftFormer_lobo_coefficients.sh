#!/bin/bash
#SBATCH --job-name=SF_lobo_coef
#SBATCH --partition=shared
#SBATCH --time=06:00:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=1
#SBATCH --output=/dcs11/hongkai/data/yhu1/One_Shifting_Results/ShiftFormer/lobo_coefficients.out
#SBATCH --error=/dcs11/hongkai/data/yhu1/One_Shifting_Results/ShiftFormer/lobo_coefficients.err

# Step 1 of the leave-one-out ShiftFormer run: fit the Pearson rule coefficients (a, b) once per
# held-out biosample, using only the other samples. Step 2 (run_ShiftFormer_one_sample_array.sh)
# reads them from ${out_dir}/lobo_pearson_coefficients.csv.
# Usage: sbatch run_ShiftFormer_lobo_coefficients.sh   (or bash; override the variables below via env)
set -euo pipefail
cd /dcs10/hongkai/data/yhu1/One_Shifting

root="${root:-/dcs11/hongkai/data/yhu1/One_Shifting_Results}"
out_dir="${out_dir:-${root}/ShiftFormer}"
datasets="${datasets:-HCA,ENCODE,10x}"  
holdout="${holdout:-biosample}" # biosample (RNA + ATAC left out together) | sample
tol="${tol:-0.02}" # acceptable: within tol * score range of the best norm
exclude="${exclude:-}" # sample names never used for training, comma separated
mkdir -p "$out_dir"

set +u
source ~/.bashrc
conda activate vae_env2
set -u
export PYTHONDONTWRITEBYTECODE=1

python -u ../One_Shifting/myproject/shiftformer_lobo_coefficients.py \
    --root "$root" \
    --datasets "$datasets" \
    --holdout "$holdout" \
    --tol "$tol" \
    --exclude "$exclude" \
    --out_dir "$out_dir"
