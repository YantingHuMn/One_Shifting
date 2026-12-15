#!/bin/bash
cd /dcs10/hongkai/data/yhu1/One_Shifting
read_dir="/dcs11/hongkai/data/yhu1/One_Shifting_Results"

export folder_name="spatial"

# train, train_dropout, baseline, step2_only, train_MLP, train_Transformer_predict, train_peak, train_gelu, train_leaky_relu, train_transformer_relu_leaky_relu
tasks="train"
has_task () { [[ ",${tasks// /}," == *",$1,"* ]]; }

dropout_keep_par_values=("")

# Select 5 representative samples from diverse tissues to assess generalizability. dropout_keep_par_values="0.3,0.5,0.7,0.9"
if [[ "$tasks" == "train_dropout" ]]; then
    dropout_keep_par_values=(0.3 0.5 0.7 0.9) #keep
fi

train_worker_script="../One_Shifting/sbatch/task/run_HCA_ENCODE_10x_one_sample_array.sh"
mlp_worker_script="../One_Shifting/sbatch/task/run_MLP_one_sample.sh"
baseline_worker_script_step1_gpu="../One_Shifting/sbatch/task/run_scVI_DCA_Saver_multi_step1.sh"
baseline_worker_script_step2_cpu="../One_Shifting/sbatch/task/run_scVI_DCA_Saver_multi_step2.sh"
tsv="../One_Shifting/data/${folder_name}_input_sample_pairs.tsv"
peak_worker_script="../One_Shifting/sbatch/task/run_peak_one_sample.sh"

log_dir="${read_dir}/${folder_name}/AAA_logs"
mkdir -p "$log_dir"
job_id_file="${log_dir}/AAA_step2_job_map.txt"
touch "$job_id_file"

# Samples
# run_first_n_sample=4
# tail -n +2 "$tsv" | awk -v n="$run_first_n_sample" 'NR <= n {print $2}' | while read -r sample_name; do
if [[ "$tasks" == "train" || "$tasks" == "baseline" ]]; then
    if [[ "$folder_name" == "HCA" ]]; then
        selected_rows="1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19"
    elif [[ "$folder_name" == "ENCODE" ]]; then
        selected_rows="1,2,3,4,5,6,7,8,9,10,11"
    elif [[ "$folder_name" == "10x" ]]; then
        selected_rows="1,2"
    elif [[ "$folder_name" == "spatial" ]]; then
        selected_rows="1,2"
    fi
else
    if [[ "$folder_name" == "HCA" ]]; then
        selected_rows="4,15"
    elif [[ "$folder_name" == "ENCODE" ]]; then
        selected_rows="1,5"
    elif [[ "$folder_name" == "10x" ]]; then
        selected_rows="1"
    fi
fi

for dropout_keep_par in "${dropout_keep_par_values[@]}"; do

    tail -n +2 "$tsv" | awk -v rows="$selected_rows" '
    BEGIN {
        if (rows == "") {
            all = 1
        } else {
            split(rows, a, ",")
            for (i in a) keep[a[i]] = 1
        }
    }
    all || keep[NR] {print $2}
    ' | while read -r sample_name; do
        if [[ -z "$sample_name" ]]; then
            echo "Skipping empty sample_name"
            continue
        fi

        train_job_id=""

        if has_task train || has_task train_dropout; then
            echo "Submitting training array for sample_name=${sample_name}"

            methods_par="VAE DCA_mse"
            # methods_par="Transformer_denoise"

            train_job_id=$(sbatch \
                --job-name="${folder_name}_${dropout_keep_par}_${sample_name}" \
                --exclude=compute-170,compute-128 \
                --partition=gpu \
                --gres=gpu:1 \
                --time=3-00:00:00 \
                --mem=128G \
                --cpus-per-task=1 \
                --array=0-3 \
                --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}",dropout_keep_par="${dropout_keep_par}",methods_par="${methods_par}" \
                --output="${log_dir}/submit_${folder_name}_gpu_${dropout_keep_par}_${sample_name}_%a.out" \
                --error="${log_dir}/submit_${folder_name}_gpu_${dropout_keep_par}_${sample_name}_%a.err" \
                "$train_worker_script" | awk '{print $4}')

            echo "Submitted training array job: ${train_job_id}"
        fi

        # if has_task train || has_task train_dropout; then
        #     echo "Submitting training array for sample_name=${sample_name}"

        #     methods_par="Transformer_denoise"

        #     train_job_id=$(sbatch \
        #         --job-name="${folder_name}_${dropout_keep_par}_${sample_name}" \
        #         --exclude=compute-170 \
        #         --partition=shared \
        #         --time=7-00:00:00 \
        #         --mem=128G \
        #         --cpus-per-task=1 \
        #         --array=0-1 \
        #         --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}",dropout_keep_par="${dropout_keep_par}",methods_par="${methods_par}" \
        #         --output="${log_dir}/submit_${folder_name}_cpu_${dropout_keep_par}_${sample_name}_%a.out" \
        #         --error="${log_dir}/submit_${folder_name}_cpu_${dropout_keep_par}_${sample_name}_%a.err" \
        #         "$train_worker_script" | awk '{print $4}')

        #     echo "Submitted training array job: ${train_job_id}"
        # fi

        # scVI, DCA
        if has_task baseline; then
            echo "Submitting training baseline array for sample_name=${sample_name}"

            baseline_gpu_job_id=$(sbatch \
                --job-name="${folder_name}_${sample_name}" \
                --exclude=compute-170 \
                --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}",dropout_keep_par="${dropout_keep_par}" \
                --output="${log_dir}/submit_${folder_name}_baseline_gpu_job_${dropout_keep_par}_${sample_name}_%a.out" \
                --error="${log_dir}/submit_${folder_name}_baseline_gpu_job_${dropout_keep_par}_${sample_name}_%a.err" \
                "$baseline_worker_script_step1_gpu" | awk '{print $4}')

            echo "Submitted training baseline array job: ${baseline_gpu_job_id}"
        fi

        # SAVER, Figure
        if has_task baseline; then
            echo "Submitting training baseline array for sample_name=${sample_name}"

            baseline_cpu_job_id=$(sbatch \
                --job-name="${folder_name}_${sample_name}" \
                --exclude=compute-170 \
                --dependency=aftercorr:${baseline_gpu_job_id} \
                --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}",dropout_keep_par="${dropout_keep_par}" \
                --output="${log_dir}/submit_${folder_name}_baseline_cpu_job_${dropout_keep_par}_${sample_name}_%a.out" \
                --error="${log_dir}/submit_${folder_name}_baseline_cpu_job_${dropout_keep_par}_${sample_name}_%a.err" \
                "$baseline_worker_script_step2_cpu" | awk '{print $4}')

            echo "Submitted training baseline array job: ${baseline_cpu_job_id}"
            if [[ -n "$baseline_cpu_job_id" ]]; then
                echo "$baseline_cpu_job_id" >> "$job_id_file"
            fi
        fi

        # Step2 only: SAVER, Figure
        if has_task step2_only; then
            echo "Submitting training baseline array for sample_name=${sample_name}"

            baseline_cpu_job_id=$(sbatch \
                --job-name="${folder_name}_${sample_name}" \
                --exclude=compute-170 \
                --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}",dropout_keep_par="${dropout_keep_par}" \
                --output="${log_dir}/submit_${folder_name}_baseline_cpu_job_${dropout_keep_par}_${sample_name}_rerun_%a.out" \
                --error="${log_dir}/submit_${folder_name}_baseline_cpu_job_${dropout_keep_par}_${sample_name}_rerun_%a.err" \
                "$baseline_worker_script_step2_cpu" | awk '{print $4}')

            echo "Submitted training baseline array job: ${baseline_cpu_job_id}"
            if [[ -n "$baseline_cpu_job_id" ]]; then
                echo "$baseline_cpu_job_id" >> "$job_id_file"
            fi
        fi

        # MLP: within-modality array (0 = RNA, 1 = ATAC), then cross-modality array
        # (2 = ATAC->RNA same genes, 3 = RNA TF->ATAC HVG, 4 = ATAC TF->RNA HVG, 5 = RNA->ATAC same genes).
        # Each task builds its own split and gene lists, so there is no dependency between them.
        # TARGET_SPACE=raw_counts writes Task 0/1 to MLP_within_*_raw_target; the transformed results stay untouched.
        if has_task train_MLP; then
            echo "Submitting MLP within-modality array for sample_name=${sample_name}"

            mlp_within_job_id=$(sbatch \
                --job-name="MLP_${folder_name}_${sample_name}" \
                --exclude=compute-170 \
                --partition=gpu \
                --gres=gpu:1 \
                --time=3-00:00:00 \
                --mem=32G \
                --cpus-per-task=4 \
                --array=0-1 \
                --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}",TARGET_SPACE="raw_counts" \
                --output="${log_dir}/submit_${folder_name}_MLP_within_raw_${sample_name}_%a.out" \
                --error="${log_dir}/submit_${folder_name}_MLP_within_raw_${sample_name}_%a.err" \
                "$mlp_worker_script" | awk '{print $4}')

            echo "Submitted MLP within-modality job: ${mlp_within_job_id}"

            mlp_cross_job_id=$(sbatch \
                --job-name="MLPx_${folder_name}_${sample_name}" \
                --exclude=compute-170 \
                --partition=gpu \
                --gres=gpu:1 \
                --time=3-00:00:00 \
                --mem=32G \
                --cpus-per-task=4 \
                --array=2-5 \
                --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}" \
                --output="${log_dir}/submit_${folder_name}_MLP_cross_${sample_name}_%a.out" \
                --error="${log_dir}/submit_${folder_name}_MLP_cross_${sample_name}_%a.err" \
                "$mlp_worker_script" | awk '{print $4}')

            echo "Submitted MLP cross-modality job: ${mlp_cross_job_id}"
        fi


        # Transformer on the same six MLP tasks (same worker, same split/gene-list rules);
        # MODEL_NAME=Transformer writes to Transformer_within_* / Transformer_cross_* folders.
        if has_task train_Transformer_predict; then
            echo "Submitting Transformer prediction arrays for sample_name=${sample_name}"

            tfp_within_job_id=$(sbatch \
                --job-name="TFP_${folder_name}_${sample_name}" \
                --exclude=compute-170 \
                --partition=gpu \
                --gres=gpu:1 \
                --time=3-00:00:00 \
                --mem=32G \
                --cpus-per-task=4 \
                --array=0-1 \
                --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}",TARGET_SPACE="raw_counts",MODEL_NAME="Transformer" \
                --output="${log_dir}/submit_${folder_name}_Transformer_within_raw_${sample_name}_%a.out" \
                --error="${log_dir}/submit_${folder_name}_Transformer_within_raw_${sample_name}_%a.err" \
                "$mlp_worker_script" | awk '{print $4}')

            echo "Submitted Transformer within-modality job: ${tfp_within_job_id}"

            tfp_cross_job_id=$(sbatch \
                --job-name="TFPx_${folder_name}_${sample_name}" \
                --exclude=compute-170 \
                --partition=gpu \
                --gres=gpu:1 \
                --time=3-00:00:00 \
                --mem=32G \
                --cpus-per-task=4 \
                --array=2-5 \
                --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}",MODEL_NAME="Transformer" \
                --output="${log_dir}/submit_${folder_name}_Transformer_cross_${sample_name}_%a.out" \
                --error="${log_dir}/submit_${folder_name}_Transformer_cross_${sample_name}_%a.err" \
                "$mlp_worker_script" | awk '{print $4}')

            echo "Submitted Transformer cross-modality job: ${tfp_cross_job_id}"
        fi
       
        # Peak:
        if has_task train_peak; then
            echo "Submitting Peak training job for sample_name=${sample_name}"

            methods_par="VAE DCA_mse"

            peak_job_id1=$(sbatch \
                --job-name="${folder_name}_${sample_name}" \
                --exclude=compute-170,compute-128 \
                --partition=gpu \
                --gres=gpu:1 \
                --time=3-00:00:00 \
                --mem=512G \
                --cpus-per-task=4 \
                --array=0-1 \
                --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}",methods_par="${methods_par}" \
                --output="${log_dir}/submit_${folder_name}_Peak_gpu_${sample_name}_%a.out" \
                --error="${log_dir}/submit_${folder_name}_Peak_gpu_${sample_name}_%a.err" \
                "$peak_worker_script" | awk '{print $4}')

            methods_par="Transformer_denoise"

            peak_job_id2=$(sbatch \
                --job-name="${folder_name}_${sample_name}" \
                --exclude=compute-170,compute-128 \
                --partition=shared \
                --time=7-00:00:00 \
                --mem=512G \
                --cpus-per-task=4 \
                --array=0 \
                --export=ALL,folder_name="${folder_name}",sample_name="${sample_name}",methods_par="${methods_par}" \
                --output="${log_dir}/submit_${folder_name}_Peak_cpu_${sample_name}_%a.out" \
                --error="${log_dir}/submit_${folder_name}_Peak_cpu_${sample_name}_%a.err" \
                "$peak_worker_script" | awk '{print $4}')

            echo "Submitted Peak training job: ${peak_job_id1} and ${peak_job_id2}"
        fi

        # Train gelu / leaky_relu
        if has_task train_gelu || has_task train_leaky_relu; then
            echo "Submitting training array for sample_name=${sample_name}"

            if has_task train_gelu; then
                activation="gelu"
            elif has_task train_leaky_relu; then
                activation="leaky_relu"
            fi

            methods_par="VAE DCA_mse"

            train_job_id=$(sbatch \
                --job-name="${folder_name}_${activation}_${dropout_keep_par}_${sample_name}" \
                --exclude=compute-170,compute-128 \
                --partition=gpu \
                --gres=gpu:1 \
                --time=3-00:00:00 \
                --mem=64G \
                --cpus-per-task=2 \
                --array=0-3 \
                --export=ALL,activation="${activation}",folder_name="${folder_name}",sample_name="${sample_name}",dropout_keep_par="${dropout_keep_par}",methods_par="${methods_par}" \
                --output="${log_dir}/submit_${folder_name}_gpu_${activation}_${dropout_keep_par}_${sample_name}_%a.out" \
                --error="${log_dir}/submit_${folder_name}_gpu_${activation}_${dropout_keep_par}_${sample_name}_%a.err" \
                "$train_worker_script" | awk '{print $4}')

            echo "Submitted training array job: ${train_job_id}"
        fi

        # Train transformer relu leaky_relu
        if has_task train_transformer_relu_leaky_relu; then
            echo "Submitting training array for sample_name=${sample_name}"

            methods_par="Transformer_denoise"

            for activation in relu leaky_relu; do

                train_job_id=$(sbatch \
                    --job-name="${folder_name}_TF_${activation}_${dropout_keep_par}_${sample_name}" \
                    --exclude=compute-170,compute-128 \
                    --partition=gpu \
                    --gres=gpu:1 \
                    --time=3-00:00:00 \
                    --mem=64G \
                    --cpus-per-task=2 \
                    --array=0-1 \
                    --export=ALL,activation="${activation}",folder_name="${folder_name}",sample_name="${sample_name}",dropout_keep_par="${dropout_keep_par}",methods_par="${methods_par}" \
                    --output="${log_dir}/submit_${folder_name}_gpu_Transformer_denoise_${activation}_${dropout_keep_par}_${sample_name}_%a.out" \
                    --error="${log_dir}/submit_${folder_name}_gpu_Transformer_denoise_${activation}_${dropout_keep_par}_${sample_name}_%a.err" \
                    "$train_worker_script" | awk '{print $4}')

                echo "Submitted training array job: ${train_job_id}"
            done
        fi
    done

done