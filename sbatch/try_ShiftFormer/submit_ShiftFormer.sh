#!/bin/bash
cd /dcs10/hongkai/data/yhu1/One_Shifting
read_dir="/dcs11/hongkai/data/yhu1/One_Shifting_Results"

for folder_name in HCA ENCODE 10x; do
    export folder_name

    worker_script="../One_Shifting/sbatch/task/run_ShiftFormer_one_sample_array.sh"
    tsv="../One_Shifting/data/${folder_name}_input_sample_pairs.tsv"

    if [[ ! -f "$tsv" ]]; then
        echo "ERROR: sample table not found: $tsv"
        exit 1
    fi

    log_dir="${read_dir}/${folder_name}/AAA_logs_ShiftFormer"
    mkdir -p "$log_dir"

    # all samples of the folder (awk also reads a last line without a trailing newline)
    tail -n +2 "$tsv" | awk 'NF {print $2}' | while read -r sample_name; do
        job_id=$(sbatch \
            --job-name="SF_${folder_name}_${sample_name}" \
            --exclude=compute-170 \
            --partition=shared \
            --time=3-00:00:00 \
            --mem=25G \
            --cpus-per-task=1 \
            --array=0-1 \
            --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}" \
            --output="${log_dir}/submit_${folder_name}_ShiftFormer_${sample_name}_%a.out" \
            --error="${log_dir}/submit_${folder_name}_ShiftFormer_${sample_name}_%a.err" \
            "$worker_script" | awk '{print $4}')
        echo "Submitted ShiftFormer ${folder_name}/${sample_name}: ${job_id}"
    done
done
