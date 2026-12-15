#!/bin/bash
set -euo pipefail

: "${MEAN_TYPES:=defined undefined_as_zero}"
PLOT_R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../R" && pwd)/run_MLP_summary_scatter_plot.R"

if [ $# -eq 0 ]; then
    sed -n '2,16p' "$0"
    exit 1
fi

# Lmod's module function references unset variables, so relax -u around it
set +u; module load conda_R 2>/dev/null || true; set -u
command -v Rscript >/dev/null || { echo "Rscript not found (module load conda_R)"; exit 1; }

n_ok=0; n_fail=0
for dir in "$@"; do
    dir="${dir%/}"
    name="$(basename "$dir")"
    parent="$(basename "$(dirname "$dir")")"
    csv="${dir}/compare_combinations_trans_norm.csv"
    echo "=================================================================="
    echo "$dir"

    if [ ! -f "$csv" ]; then
        echo "[SKIP] no compare CSV: $csv"; n_fail=$((n_fail + 1)); continue
    fi
    case "$parent" in
        *_INPUT_*) sample="${parent%_INPUT_*}" ;;
        *) echo "[SKIP] parent folder '$parent' is not <sample>_INPUT_<modality>"; n_fail=$((n_fail + 1)); continue ;;
    esac

    case "$name" in
        Transformer_*) model="Transformer" ;;
        MLP_*)         model="MLP" ;;
        *) echo "[SKIP] '$name' is not a Transformer_* or MLP_* folder"; n_fail=$((n_fail + 1)); continue ;;
    esac
    name="${name#"${model}"_}"

    case "$name" in
        within_"${sample}"_*_raw_target)
            task="within_raw"; space="raw_counts"
            modality="${name#within_"${sample}"_}"; modality="${modality%_raw_target}" ;;
        within_"${sample}"_*_transformed_target)
            task="within"; space="raw_counts,target_space"
            modality="${name#within_"${sample}"_}"; modality="${modality%_transformed_target}" ;;
        cross_"${sample}"_*_to_"${sample}"_*)
            task="cross"; space="original_scale"
            modality="${name#cross_}"; modality="${modality//"${sample}_"/}" ;;
        *)
            echo "[SKIP] '${model}_$name' is not a within_/cross_ folder of sample '$sample'"
            n_fail=$((n_fail + 1)); continue ;;
    esac

    for mt in $MEAN_TYPES; do
        case "$mt" in
            defined)           out_dir="${dir}/figures" ;;
            undefined_as_zero) out_dir="${dir}/figures_undefined_as_zero" ;;
            *) echo "MEAN_TYPES entry '$mt' must be defined or undefined_as_zero"; exit 1 ;;
        esac
        echo "--- model=$model sample=$sample task=$task modality=$modality space=$space mean_type=$mt"
        if Rscript "$PLOT_R" \
                --csv "$csv" \
                --sample "$sample" \
                --task "$task" \
                --model "$model" \
                --modality "$modality" \
                --space "$space" \
                --mean_type "$mt" \
                --out_dir "$out_dir"; then
            n_ok=$((n_ok + 1))
        else
            echo "[FAIL] $dir ($mt)"; n_fail=$((n_fail + 1))
        fi
    done
done

echo "=================================================================="
echo "Done: ${n_ok} figure(s) drawn, ${n_fail} skipped/failed"
[ "$n_fail" -eq 0 ]
