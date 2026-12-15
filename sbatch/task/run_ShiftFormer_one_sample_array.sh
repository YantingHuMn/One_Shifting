#!/bin/bash
#SBATCH --job-name=HCA
#SBATCH --partition=gpu
# #SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH --mem=70G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-1
#SBATCH --output=
#SBATCH --error=
#SBATCH --mail-user=yhu157@jh.edu
#SBATCH --mail-type=END,FAIL

# ShiftFormer on one sample. Array task 0 = INPUT_RNA, 1 = INPUT_ATAC.
set -euo pipefail
cd /dcs10/hongkai/data/yhu1/One_Shifting

read_dir="/dcs11/hongkai/data/yhu1/One_Shifting_Results"

if [[ -z "${folder_name:-}" || -z "${sample_name:-}" ]]; then
    echo "ERROR: folder_name and sample_name must be set"
    exit 1
fi

mods=(RNA ATAC)
mod=${mods[${SLURM_ARRAY_TASK_ID}]}
sample_dir="${read_dir}/${folder_name}/${sample_name}_INPUT_${mod}"
input="${sample_dir}/${sample_name}_${mod}/Count_Matrix_norm_by_no_norm.feather"
out_dir="${sample_dir}/ShiftFormer"

echo "======================================"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-} SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "folder_name=${folder_name} sample_name=${sample_name} mod=${mod}"
echo "input=${input}"
echo "out_dir=${out_dir}"
echo "HOSTNAME=$(hostname)"
echo "======================================"

if [[ ! -f "$input" ]]; then
    echo "ERROR: input not found: $input"
    exit 1
fi

set +u
source ~/.bashrc
conda activate vae_env2
set -u
export PYTHONDONTWRITEBYTECODE=1

# leave-one-out Pearson coefficients (made by run_ShiftFormer_lobo_coefficients.sh)
coef_csv="${coef_csv:-${read_dir}/ShiftFormer/lobo_pearson_coefficients.csv}"
if [[ ! -f "$coef_csv" ]]; then
    echo "ERROR: coefficient file not found: $coef_csv (run run_ShiftFormer_lobo_coefficients.sh first)"
    exit 1
fi
coef=$(awk -F, -v d="$folder_name" -v s="$sample_name" -v m="$mod" \
    'NR > 1 && $2 == d && $3 == s && $4 == m {print $6, $7}' "$coef_csv")
if [[ $(wc -w <<< "$coef") -ne 2 ]]; then
    echo "ERROR: no unique coefficients for ${folder_name}/${sample_name}/${mod} in $coef_csv"
    exit 1
fi
read -r a b <<< "$coef"
echo "leave-one-out pearson coefficients: a=${a} b=${b}"

rm -rf "$out_dir"
python ../One_Shifting/myproject/run_shiftformer.py "$input" "$out_dir" \
    --pearson_intercept "$a" --pearson_slope "$b"