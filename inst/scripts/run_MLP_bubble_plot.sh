#!/bin/bash
# Bubble plot for the MLP / Transformer prediction tasks: compare the six transformations,
# after choosing the best normalization per transformation (Pearson + Spearman combined rank).
#
# One figure per method (MLP, Transformer): collects that method's {within,cross}_* folders
# under READ_DIR, i.e. every task whose input modality is this READ_DIR. Columns: all Pearson
# first, then all Spearman. The summary CSV is rebuilt
# from scratch each time (not appended across runs), so re-running never duplicates rows.
# Evaluation scale: raw-count scale for every task (within: raw_counts, cross: original_scale).
#
# Two bubble sets per method:
#   defined           -> ${READ_DIR}/predict_bubble_plot_summary_<method>_defined_performance.png
#   undefined_as_zero -> ${READ_DIR}/predict_bubble_plot_summary_<method>_undefined_as_zero_performance.png
READ_DIR="${1:-}"
if [ -z "$READ_DIR" ]; then
    echo "Usage: bash run_MLP_bubble_plot.sh <READ_DIR = .../<sample>_INPUT_<RNA|ATAC>>"
    exit 1
fi
READ_DIR="${READ_DIR%/}"

parent="$(basename "$READ_DIR")"
case "$parent" in
    *_INPUT_*) sample_name="${parent%_INPUT_*}" ;;
    *) echo "READ_DIR '$READ_DIR' is not <sample>_INPUT_<modality>"; exit 1 ;;
esac

all_trans_factor=("no_trans" "count+1" "sqrt" "sqrt+1" "log2" "log2(count+2)")
mean_types=("defined" "undefined_as_zero")
methods=("MLP" "Transformer")

echo "READ_DIR: $READ_DIR"
echo "sample_name: $sample_name"

module load conda_R

# array tasks of the same sample share READ_DIR; only one rebuilds the summary at a time
LOCK_DIR="$READ_DIR/.predict_bubble_lock"
MAX_WAIT=600
waited=0
until mkdir "$LOCK_DIR" 2>/dev/null; do
    if (( waited >= MAX_WAIT )); then
        echo "[ERROR] Waited ${MAX_WAIT}s for $LOCK_DIR; remove it if no other job is running"
        exit 1
    fi
    echo "Waiting for bubble lock..."
    sleep 5
    waited=$((waited + 5))
done
trap 'rmdir "$LOCK_DIR" 2>/dev/null' EXIT

for method in "${methods[@]}"; do
for mean_type in "${mean_types[@]}"; do
    out_csv="${READ_DIR}/predict_bubble_plot_summary_${method}_${mean_type}.csv"
    rm -f "$out_csv"

    echo "=== Bubble summary (${method}, ${mean_type}) ==="
    for dir in "$READ_DIR"/${method}_{within,cross}_*; do
        [ -d "$dir" ] || continue
        name="$(basename "$dir")"
        csv="${dir}/compare_combinations_trans_norm.csv"
        if [ ! -f "$csv" ]; then
            echo "[WARN] Missing: $csv"
            continue
        fi

        rest="${name#"${method}"_}"
        case "$rest" in
            within_"${sample_name}"_*_raw_target)
                task="within_raw"; space="raw_counts"
                modality="${rest#within_"${sample_name}"_}"; modality="${modality%_raw_target}" ;;
            within_"${sample_name}"_*_transformed_target)
                task="within"; space="raw_counts"
                modality="${rest#within_"${sample_name}"_}"; modality="${modality%_transformed_target}" ;;
            cross_"${sample_name}"_*_to_"${sample_name}"_*)
                task="cross"; space="original_scale"
                modality="${rest#cross_}"; modality="${modality//"${sample_name}_"/}" ;;
            *)
                echo "[WARN] Not a within_/cross_ folder of ${sample_name}: $name"
                continue ;;
        esac

        echo "[INFO] ${method} | ${task}_${modality} | space=${space}"
        Rscript ../One_Shifting/R/Step_post_summary_bubble_MLP.R \
            "$method" \
            "${task}_${modality}" \
            "$csv" \
            "$space" \
            "$mean_type" \
            "${dir}/bubble_best_norm_${mean_type}.csv" \
            "$out_csv" \
            "${all_trans_factor[@]}"
    done

    if [ ! -f "$out_csv" ]; then
        echo "[WARN] No rows for ${method} ${mean_type}; nothing to plot"
        continue
    fi

    if [ "$mean_type" = "defined" ]; then
        subtitle="${sample_name} ${method}: mean gene-wise correlation, undefined correlations excluded"
    else
        subtitle="${sample_name} ${method}: mean gene-wise correlation, undefined correlations counted as 0"
    fi

    echo "=== Draw Bubble Plot (${method}, ${mean_type}) ==="
    Rscript ../One_Shifting/R/run_plot_summary_bubble_table_MLP.R \
        "$out_csv" \
        "$subtitle"
done
done

echo "=== Done: ${READ_DIR}/predict_bubble_plot_summary_* ==="
