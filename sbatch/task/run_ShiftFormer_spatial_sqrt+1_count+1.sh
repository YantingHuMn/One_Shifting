#!/bin/bash
#SBATCH --job-name=spatial_SF_sqrt1_count1
#SBATCH --partition=shared
#SBATCH --time=1-00:00:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=1
#SBATCH --exclude=compute-124
#SBATCH --array=0-7
#SBATCH --output=/dcs11/hongkai/data/yhu1/One_Shifting_Results/spatial/AAA_logs/ShiftFormer_sqrt+1_count+1_%A_%a.out
#SBATCH --error=/dcs11/hongkai/data/yhu1/One_Shifting_Results/spatial/AAA_logs/ShiftFormer_sqrt+1_count+1_%A_%a.err
#SBATCH --mail-user=yhu157@jh.edu
#SBATCH --mail-type=END,FAIL

# ShiftFormer only, transformations sqrt+1 and count+1 (default script uses log2(count+2)),
# 2 spatial samples x RNA/ATAC = 4 data -> 8 tasks.
# Outputs go to the same <sample>_INPUT_<mod>/ShiftFormer as log2(count+2); nothing there is
# removed (feathers carry <trans> in their names; config/report get a _trans_by_<trans> suffix).

set -euo pipefail
cd /dcs10/hongkai/data/yhu1/One_Shifting

read_dir="/dcs11/hongkai/data/yhu1/One_Shifting_Results"
folder_name="spatial"

samples=(HumanBrain_50um HumanMelanoma_SlideTags)
mods=(RNA ATAC)
transformations=("sqrt+1" "count+1")

n_total=$(( ${#samples[@]} * ${#mods[@]} * ${#transformations[@]} ))
task_id=${SLURM_ARRAY_TASK_ID}
if (( task_id >= n_total )); then
    echo "ERROR: SLURM_ARRAY_TASK_ID=${task_id} exceeds total tasks=${n_total}"
    exit 1
fi
# task_id -> (sample, mod, trans), trans varies fastest
trans=${transformations[$(( task_id % ${#transformations[@]} ))]}
mod=${mods[$(( task_id / ${#transformations[@]} % ${#mods[@]} ))]}
sample_name=${samples[$(( task_id / (${#transformations[@]} * ${#mods[@]}) ))]}

sample_dir="${read_dir}/${folder_name}/${sample_name}_INPUT_${mod}"
input="${sample_dir}/${sample_name}_${mod}/Count_Matrix_norm_by_no_norm.feather"
out_dir="${sample_dir}/ShiftFormer"

echo "======================================"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-} SLURM_ARRAY_TASK_ID=${task_id}"
echo "folder_name=${folder_name} sample_name=${sample_name} mod=${mod} transformation=${trans}"
echo "ShiftFormer input=${input}"
echo "ShiftFormer out_dir=${out_dir}"
echo "HOSTNAME=$(hostname)"
echo "======================================"

if [[ ! -f "$input" ]]; then
    echo "ERROR: input not found: $input"
    exit 1
fi

# ~/.bashrc / conda hooks may return non-zero on compute nodes; do not let set -e stop here
set +eu
source ~/.bashrc
conda activate vae_env2
set -eu
if [[ "${CONDA_DEFAULT_ENV:-}" != "vae_env2" ]]; then
    echo "ERROR: conda activate vae_env2 failed (CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-})"
    exit 1
fi
echo "python: $(which python)"
export PYTHONDONTWRITEBYTECODE=1

# package default rule for the norm (fitted on log2(count+2)); same settings as run_shiftformer.py
echo "pearson coefficients: package default a=2.048 b=0.781 (all 64 HCA/ENCODE/10x samples)"
# no rm -rf: out_dir also holds the log2(count+2) results
python ../One_Shifting/myproject/run_shiftformer.py "$input" "$out_dir" \
    --transformation "$trans"
