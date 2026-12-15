#!/bin/bash
#SBATCH --job-name=multi_One_Shifting
#SBATCH --partition=shared
#SBATCH --time=3-00:00:00
#SBATCH --mem=256G
#SBATCH --cpus-per-task=1
#SBATCH --array=0
#SBATCH --output=/dcs11/hongkai/data/yhu1/One_Shifting_Results/logs/submit_multi_%A_%a.out
#SBATCH --error=/dcs11/hongkai/data/yhu1/One_Shifting_Results/logs/submit_multi_%A_%a.err
#SBATCH --mail-user=yhu157@alumni.jh.edu
#SBATCH --mail-type=END,FAIL

my_dir="/dcs10/hongkai/data/yhu1"
out_dir="/dcs11/hongkai/data/yhu1/One_Shifting_Results"

mkdir -p "${out_dir}/logs"

folder_names=("spatial")
folder_name="${folder_names[$SLURM_ARRAY_TASK_ID]}"

# Rscript-generated results go into out_dir/folder_name
folder_out_dir="${out_dir}/${folder_name}"
mkdir -p "${folder_out_dir}"

echo "SLURM_ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID}"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "folder_name=${folder_name}"
echo "folder_out_dir=${folder_out_dir}"

# Step 1-2: input/sample pairs (already prepared in the repo)
pair_tsv="${my_dir}/One_Shifting/data/${folder_name}_input_sample_pairs.tsv"
if [[ ! -f "$pair_tsv" ]]; then
    echo "ERROR: $pair_tsv not found"
    exit 1
fi

echo "Input/sample pairs for ${folder_name}:"
cat "$pair_tsv"

# Step 3: Create Count Matrix
module load conda_R
export RETICULATE_PYTHON="/users/yhu1/.conda/envs/scvi_env/bin/python"

echo "Using Python (RETICULATE_PYTHON):"
echo "$RETICULATE_PYTHON"
"$RETICULATE_PYTHON" -c "import anndata, h5py, numpy; print('anndata', anndata.__version__); print('h5py', h5py.__version__); print('numpy', numpy.__version__)"

echo "Using Rscript:"
which Rscript
Rscript --version

tail -n +2 "$pair_tsv" | while IFS=$'\t' read -r input_path sample_name; do
    if [[ -z "$input_path" || -z "$sample_name" ]]; then
        echo "Skipping empty line"
        continue
    fi

    echo "======================================"
    echo "Running:"
    echo "folder_name=${folder_name}"
    echo "input_path=${input_path}"
    echo "sample_name=${sample_name}"
    echo "folder_out_dir=${folder_out_dir}"
    echo "======================================"

    Rscript "${my_dir}/One_Shifting/R/load_rna_atac_from_h5ad.R" \
        "$input_path" \
        "$sample_name" \
        "$folder_out_dir"

    status=$?

    if [[ "$status" -ne 0 ]]; then
        echo "ERROR: Rscript failed for folder_name=${folder_name}, sample_name=${sample_name}"
        echo "Exit status: $status"
        exit "$status"
    fi
done
