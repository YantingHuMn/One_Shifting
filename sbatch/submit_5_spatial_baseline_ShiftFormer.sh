#!/bin/bash
# Spatial: scVI, DCA, SAVER (+ correlation figures) and ShiftFormer (default rule, a=2.048 b=0.781)
# Step 1 (GPU): scVI, DCA, ShiftFormer      Step 2 (CPU, after step 1): SAVER, Figure
cd /dcs10/hongkai/data/yhu1/One_Shifting
read_dir="/dcs11/hongkai/data/yhu1/One_Shifting_Results"

folder_name="spatial"
worker_script="../One_Shifting/sbatch/task/run_spatial_baseline_ShiftFormer_one_sample_array.sh"
tsv="../One_Shifting/data/${folder_name}_input_sample_pairs.tsv"

if [[ ! -f "$tsv" ]]; then
    echo "ERROR: sample table not found: $tsv"
    exit 1
fi

log_dir="${read_dir}/${folder_name}/AAA_logs"
mkdir -p "$log_dir"

tail -n +2 "$tsv" | awk 'NF {print $2}' | while read -r sample_name; do
    # scVI, DCA, ShiftFormer
    gpu_job_id=$(sbatch \
        --job-name="${folder_name}_${sample_name}" \
        --exclude=compute-170 \
        --partition=gpu \
        --gres=gpu:1 \
        --time=3-00:00:00 \
        --mem=128G \
        --cpus-per-task=4 \
        --array=0-1 \
        --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}",steps="scVI+DCA+ShiftFormer" \
        --output="${log_dir}/submit_${folder_name}_baseline_SF_gpu_job_${sample_name}_%a.out" \
        --error="${log_dir}/submit_${folder_name}_baseline_SF_gpu_job_${sample_name}_%a.err" \
        "$worker_script" | awk '{print $4}')
    echo "Submitted scVI/DCA/ShiftFormer ${folder_name}/${sample_name}: ${gpu_job_id}"

    # SAVER, Figure (Figure needs the scVI / DCA outputs of the same array task)
    cpu_job_id=$(sbatch \
        --job-name="${folder_name}_${sample_name}" \
        --exclude=compute-170 \
        --partition=shared \
        --gres=none \
        --time=3-00:00:00 \
        --mem=256G \
        --cpus-per-task=12 \
        --array=0-1 \
        --dependency=aftercorr:${gpu_job_id} \
        --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}",steps="SAVER+Figure" \
        --output="${log_dir}/submit_${folder_name}_baseline_SF_cpu_job_${sample_name}_%a.out" \
        --error="${log_dir}/submit_${folder_name}_baseline_SF_cpu_job_${sample_name}_%a.err" \
        "$worker_script" | awk '{print $4}')
    echo "Submitted SAVER/Figure ${folder_name}/${sample_name}: ${cpu_job_id}"
done
