#!/bin/bash
#SBATCH --job-name=spatial_baseline_SF
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-1
#SBATCH --output=
#SBATCH --error=
#SBATCH --mail-user=yhu157@jh.edu
#SBATCH --mail-type=END,FAIL

set -euo pipefail
cd /dcs10/hongkai/data/yhu1/One_Shifting

read_dir="/dcs11/hongkai/data/yhu1/One_Shifting_Results"
folder_name="${folder_name:-spatial}"
steps="${steps:-scVI+DCA+SAVER+Figure+ShiftFormer}"
steps="${steps//+/,}"
has_step () { [[ ",${steps// /}," == *",$1,"* ]]; }

if [[ -z "${sample_name:-}" ]]; then
    echo "ERROR: sample_name must be set"
    exit 1
fi

dropout_keep_par="${dropout_keep_par:-}"
activation="${activation:-}"
LOSS="zinb"
export sample_name folder_name dropout_keep_par activation

mods=(RNA ATAC)
configs=(
    "../One_Shifting/inst/config/config_run_multi_RNA_HCA_10x_ENCODE.sh"
    "../One_Shifting/inst/config/config_run_multi_ATAC_HCA_10x_ENCODE.sh"
)
task_id=${SLURM_ARRAY_TASK_ID}
if (( task_id >= ${#mods[@]} )); then
    echo "ERROR: SLURM_ARRAY_TASK_ID=${task_id} exceeds total tasks=${#mods[@]}"
    exit 1
fi
mod=${mods[$task_id]}
config=${configs[$task_id]}

echo "======================================"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-} SLURM_ARRAY_TASK_ID=${task_id}"
echo "folder_name=${folder_name} sample_name=${sample_name} mod=${mod}"
echo "steps=${steps}"
echo "config=${config}"
echo "HOSTNAME=$(hostname)"
echo "======================================"

# baselines
baseline_steps=""
for s in scVI DCA SAVER Figure; do
    if has_step "$s"; then baseline_steps="${baseline_steps:+${baseline_steps},}${s}"; fi
done
if [[ -n "$baseline_steps" ]]; then
    if [[ ",${baseline_steps}," == *",scVI,"* || ",${baseline_steps}," == *",DCA,"* ]]; then
        nvidia-smi || true
    fi
    set +u
    bash ../One_Shifting/inst/scripts/run_scVI_DCA_Saver.sh \
        "$config" \
        $LOSS \
        "$baseline_steps"
    set -u
fi

# ShiftFormer
if has_step ShiftFormer; then
    sample_dir="${read_dir}/${folder_name}/${sample_name}_INPUT_${mod}"
    input="${sample_dir}/${sample_name}_${mod}/Count_Matrix_norm_by_no_norm.feather"
    out_dir="${sample_dir}/ShiftFormer"
    echo "ShiftFormer input=${input}"
    echo "ShiftFormer out_dir=${out_dir}"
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

    # no --pearson_intercept/--pearson_slope: package default rule, fitted on all 64 samples
    echo "pearson coefficients: package default a=2.048 b=0.781 (all 64 HCA/ENCODE/10x samples)"
    rm -rf "$out_dir"
    python ../One_Shifting/myproject/run_shiftformer.py "$input" "$out_dir"
fi
