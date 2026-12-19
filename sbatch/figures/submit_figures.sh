
module load conda_R

# Find the typical sample by median rank
# rm -f /dcs07/hongkai/data/yhu1/One_Shifting_Results/col_reverse_representative_sample_ranking.csv
# Rscript /dcs10/hongkai/data/yhu1/One_Shifting/R/typical_sample_find.R 

# Plot the method specific scatter plot
cd /dcs10/hongkai/data/yhu1/One_Shifting 
BASE_DIR="/dcs11/hongkai/data/yhu1/One_Shifting_Results"

# Figure 2
folder_name="HCA"
sample_name="MA11_heart"
norm="10000"
trans="log2(count+2)"
method="Transformer_denoise"

# pearson
Rscript ../One_Shifting/R/figures/sample_scatter.R \
    "${BASE_DIR}/${folder_name}/${sample_name}_INPUT_RNA/${method}/given_${sample_name}_ATAC_no_norm_no_trans/Figures_col_v1_raw__v2_raw__recon_revtrans_revnorm/d_pearson_v1_recon_reverse_trans_norm_col_scatter_v1_trans_${trans}_norm_${norm}_v2_trans_no_trans_norm_no_norm.csv" \
    "${BASE_DIR}/Paper_Figures/One_shifting_sample_eg/${sample_name}_INPUT_RNA_${method}_col_v1_reverse_pearson_trans_${trans}_norm_${norm}_v2_trans_no_trans_norm_no_norm.png" \
    "Pearson" \
    "${norm}" \
    "${trans}" \
    "${sample_name}"

# spearman
norm="1000000"
Rscript ../One_Shifting/R/figures/sample_scatter.R \
    "${BASE_DIR}/${folder_name}/${sample_name}_INPUT_RNA/${method}/given_${sample_name}_ATAC_no_norm_no_trans/Figures_col_v1_raw__v2_raw__recon_revtrans_revnorm/g_spearman_v1_recon_reverse_trans_norm_col_scatter_v1_trans_${trans}_norm_${norm}_v2_trans_no_trans_norm_no_norm.csv" \
    "${BASE_DIR}/Paper_Figures/One_shifting_sample_eg/${sample_name}_INPUT_RNA_${method}_col_v1_reverse_spearman_trans_${trans}_norm_${norm}_v2_trans_no_trans_norm_no_norm.png" \
    "Spearman" \
    "${norm}" \
    "${trans}" \
    "${sample_name}"

# Plot the scatter combination summary
Rscript ../One_Shifting/R/figures/sample_trans_norm_combination.R \
    "${BASE_DIR}/${folder_name}/${sample_name}_INPUT_RNA/${method}/given_${sample_name}_ATAC_no_norm_no_trans/Figures_col_v1_raw__v2_raw__recon_revtrans_revnorm/plots_summary_pearson_col_gene_v1_recon_reverse_trans_norm.csv" \
    "${BASE_DIR}/Paper_Figures/One_shifting_sample_eg/${sample_name}_${method}_pearson_summary.png" \
    "Pearson" \
    "${sample_name}" \
    "Transformer"   

Rscript ../One_Shifting/R/figures/sample_trans_norm_combination.R \
    "${BASE_DIR}/${folder_name}/${sample_name}_INPUT_RNA/${method}/given_${sample_name}_ATAC_no_norm_no_trans/Figures_col_v1_raw__v2_raw__recon_revtrans_revnorm/plots_summary_spearman_col_gene_v1_recon_reverse_trans_norm.csv" \
    "${BASE_DIR}/Paper_Figures/One_shifting_sample_eg/${sample_name}_${method}_spearman_summary.png" \
    "Spearman" \
    "${sample_name}" \
    "Transformer"


# Supplementary1 - ATAC Eg
folder_name="HCA"
sample_name="MA11_heart"
norm="1000000"
trans="log2(count+2)"
method="Transformer_denoise"

# pearson
Rscript ../One_Shifting/R/figures/sample_scatter.R \
    "${BASE_DIR}/${folder_name}/${sample_name}_INPUT_ATAC/${method}/given_${sample_name}_RNA_no_norm_no_trans/Figures_col_v1_raw__v2_raw__recon_revtrans_revnorm/d_pearson_v1_recon_reverse_trans_norm_col_scatter_v1_trans_${trans}_norm_${norm}_v2_trans_no_trans_norm_no_norm.csv" \
    "${BASE_DIR}/Paper_Figures/One_shifting_sample_eg/${sample_name}_INPUT_ATAC_${method}_col_v1_reverse_pearson_trans_${trans}_norm_${norm}_v2_trans_no_trans_norm_no_norm.png" \
    "Pearson" \
    "${norm}" \
    "${trans}" \
    "${sample_name}"

# spearman
norm="1000000"
Rscript ../One_Shifting/R/figures/sample_scatter.R \
    "${BASE_DIR}/${folder_name}/${sample_name}_INPUT_ATAC/${method}/given_${sample_name}_RNA_no_norm_no_trans/Figures_col_v1_raw__v2_raw__recon_revtrans_revnorm/g_spearman_v1_recon_reverse_trans_norm_col_scatter_v1_trans_${trans}_norm_${norm}_v2_trans_no_trans_norm_no_norm.csv" \
    "${BASE_DIR}/Paper_Figures/One_shifting_sample_eg/${sample_name}_INPUT_ATAC_${method}_col_v1_reverse_spearman_trans_${trans}_norm_${norm}_v2_trans_no_trans_norm_no_norm.png" \
    "Spearman" \
    "${norm}" \
    "${trans}" \
    "${sample_name}"


# Plot the scatter combination summary
Rscript ../One_Shifting/R/figures/sample_trans_norm_combination.R \
    "${BASE_DIR}/${folder_name}/${sample_name}_INPUT_ATAC/${method}/given_${sample_name}_RNA_no_norm_no_trans/Figures_col_v1_raw__v2_raw__recon_revtrans_revnorm/plots_summary_pearson_col_gene_v1_recon_reverse_trans_norm.csv" \
    "${BASE_DIR}/Paper_Figures/One_shifting_sample_eg/${sample_name}_INPUT_ATAC_${method}_pearson_summary.png" \
    "Pearson" \
    "${sample_name}" \
    "Transformer"   

Rscript ../One_Shifting/R/figures/sample_trans_norm_combination.R \
    "${BASE_DIR}/${folder_name}/${sample_name}_INPUT_ATAC/${method}/given_${sample_name}_RNA_no_norm_no_trans/Figures_col_v1_raw__v2_raw__recon_revtrans_revnorm/plots_summary_spearman_col_gene_v1_recon_reverse_trans_norm.csv" \
    "${BASE_DIR}/Paper_Figures/One_shifting_sample_eg/${sample_name}_INPUT_ATAC_${method}_spearman_summary.png" \
    "Spearman" \
    "${sample_name}" \
    "Transformer"



# Average bubble plot
tsv="../One_Shifting/data/HCA_input_sample_pairs.tsv,../One_Shifting/data/ENCODE_input_sample_pairs.tsv,../One_Shifting/data/10x_input_sample_pairs.tsv"
Rscript ../One_Shifting/R/figures/average_rna_atac_bubble_plot.R \
    "$BASE_DIR" \
    "$tsv" \
    "all" \
    "col" \
    "${BASE_DIR}/Paper_Figures/One_shifting_sample_eg"




# Gelu Leaky_relu
BASE_DIR="/dcs11/hongkai/data/yhu1/One_Shifting_Results"
tsv="../One_Shifting/data/HCA_input_sample_pairs.tsv,../One_Shifting/data/ENCODE_input_sample_pairs.tsv,../One_Shifting/data/10x_input_sample_pairs.tsv"
for act in relu gelu leaky_relu; do
    Rscript ../One_Shifting/R/figures/average_rna_atac_bubble_plot.R \
        "$BASE_DIR" \
        "$tsv" \
        "4,15;1,5;1" \
        "col" \
        "${BASE_DIR}/Paper_Figures/gelu_leaky_relu" \
        "$act"
done


# Figure -- baseline
BASE_DIR="/dcs11/hongkai/data/yhu1/One_Shifting_Results"
tsv="../One_Shifting/data/HCA_input_sample_pairs.tsv,../One_Shifting/data/ENCODE_input_sample_pairs.tsv,../One_Shifting/data/10x_input_sample_pairs.tsv"
for modality in RNA ATAC; do
    for method in VAE DCA_mse Transformer_denoise; do
        Rscript ../One_Shifting/R/figures/run_paper_figure_baseline_vs_method.R \
            "$BASE_DIR" \
            "HCA,ENCODE,10x" \
            "$method" \
            "$modality" \
            "${BASE_DIR}/Paper_Figures/baseline_compare/${modality}/${method}" \
            "pearson,spearman" \
            "$tsv" \
            || break
    done
done


BASE_DIR="/dcs11/hongkai/data/yhu1/One_Shifting_Results"
tsv="../One_Shifting/data/HCA_input_sample_pairs.tsv,../One_Shifting/data/ENCODE_input_sample_pairs.tsv,../One_Shifting/data/10x_input_sample_pairs.tsv"
for modality in RNA ATAC; do
    for method in ShiftFormer; do
        Rscript ../One_Shifting/R/figures/run_paper_figure_baseline_vs_ShiftFormer.R \
            "$BASE_DIR" \
            "HCA,ENCODE,10x" \
            "$method" \
            "$modality" \
            "${BASE_DIR}/Paper_Figures/baseline_compare/${modality}/${method}" \
            "pearson,spearman" \
            "$tsv" \
            || break
    done
done

# ## Plot with baseline (single sample)
trans="log2(count+2)"
norm="1000"
input="RNA"
ref="ATAC"
sample="KTBpool11"
folder="HCA"
Rscript ../One_Shifting/R/figures/sample_scvi_dca_saver.R \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results/${folder}/${sample}_INPUT_${input}/Transformer_denoise/given_${sample}_${ref}_no_norm_no_trans/Figures_col_v1_raw__v2_raw__recon_revtrans_revnorm/d_pearson_v1_recon_reverse_trans_norm_col_scatter_v1_trans_${trans}_norm_${norm}_v2_trans_no_trans_norm_no_norm.csv" \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results/${folder}/${sample}_INPUT_${input}/scVI/Figures_col/d_pearson_col_scatter_v1_trans_no_trans_norm_no_norm_v2_trans_no_trans_norm_no_norm.csv" \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results/${folder}/${sample}_INPUT_${input}/DCA/Figures_col/d_pearson_col_scatter_v1_trans_no_trans_norm_no_norm_v2_trans_no_trans_norm_no_norm.csv" \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results/${folder}/${sample}_INPUT_${input}/SAVER/Figures_col/d_pearson_col_scatter_v1_trans_no_trans_norm_no_norm_v2_trans_no_trans_norm_no_norm.csv" \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results/Paper_Figures/${sample}_${input}_Transformer_baseline_pearson.png" \
    "Pearson" \
    "${sample}"     

Rscript ../One_Shifting/R/figures/sample_scvi_dca_saver.R \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results/${folder}/${sample}_INPUT_${input}/Transformer_denoise/given_${sample}_${ref}_no_norm_no_trans/Figures_col_v1_raw__v2_raw__recon_revtrans_revnorm/g_spearman_v1_recon_reverse_trans_norm_col_scatter_v1_trans_${trans}_norm_${norm}_v2_trans_no_trans_norm_no_norm.csv" \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results/${folder}/${sample}_INPUT_${input}/scVI/Figures_col/g_spearman_col_scatter_v1_trans_no_trans_norm_no_norm_v2_trans_no_trans_norm_no_norm.csv" \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results/${folder}/${sample}_INPUT_${input}/DCA/Figures_col/g_spearman_col_scatter_v1_trans_no_trans_norm_no_norm_v2_trans_no_trans_norm_no_norm.csv" \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results/${folder}/${sample}_INPUT_${input}/SAVER/Figures_col/g_spearman_col_scatter_v1_trans_no_trans_norm_no_norm_v2_trans_no_trans_norm_no_norm.csv" \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results/Paper_Figures/${sample}_${input}_Transformer_baseline_spearman.png" \
    "Spearman" \
    "${sample}"
# python /dcs10/hongkai/data/yhu1/One_Shifting/myproject/rank_curve_real_data.py \
#     --data_path1 "/dcs10/hongkai/data/yhu1/One_Shifting_Results/10x/10k_PBMC_Multiome_nextgem_Chromium_Controller_INPUT_ATAC/10k_PBMC_Multiome_nextgem_Chromium_Controller_ATAC/Count_Matrix_norm_by_no_norm.feather" \
#     --data_path2 "/dcs10/hongkai/data/yhu1/One_Shifting_Results/10x/10k_PBMC_Multiome_nextgem_Chromium_Controller_INPUT_ATAC/10k_PBMC_Multiome_nextgem_Chromium_Controller_RNA/Count_Matrix_norm_by_no_norm.feather" \
#     --out /dcs10/hongkai/data/yhu1/One_Shifting_Results/10x/10k_PBMC_Multiome_nextgem_Chromium_Controller_INPUT_ATAC/AAA_rank_curve_ATAC_norm_no_norm.csv



# Line plot
module load conda_R
N_CORES=16 Rscript ../One_Shifting/R/check_calculate_sparsity.R \
    ${BASE_DIR}/HCA_input_sample_pairs.tsv \
    ${BASE_DIR}/ENCODE_input_sample_pairs.tsv \
    ${BASE_DIR}/10x_input_sample_pairs.tsv \
    ${BASE_DIR}/sample_sparsity.csv


N_CORES=16 Rscript ../One_Shifting/R/figures/line_plot_1_add_stats_to_sparsity.R \
    ${BASE_DIR}/HCA_input_sample_pairs.tsv \
    ${BASE_DIR}/ENCODE_input_sample_pairs.tsv \
    ${BASE_DIR}/10x_input_sample_pairs.tsv \
    ${BASE_DIR}/sample_sparsity.csv \
    VAE,DCA_mse,scVI_mse,Transformer_denoise

Methods=("VAE" "DCA_mse" "scVI_mse" "Transformer_denoise")

for Method in "${Methods[@]}"; do
    Rscript ../One_Shifting/R/figures/line_plot_2_plot_scatter.R \
        "${BASE_DIR}/sample_sparsity.csv" \
        "$Method" \
        "RNA,ATAC" \
        "pearson,spearman" \
        "performance,residual" \
        "${BASE_DIR}/Paper_Figures/sparsity"
done



# Dropout
BASE_DIR="/dcs11/hongkai/data/yhu1/One_Shifting_Results"
# for method in VAE DCA_mse Transformer_denoise; do
for method in Transformer_denoise; do
# "dropout_keep_performance,dropout_keep_compensation,dropout_keep_shift_advantage,dropout_sparsity_performance"
    Rscript ../One_Shifting/R/figures/plot_dropout_sparsity_performance.R \
        "$BASE_DIR" \
        "./data/dropout_samples.tsv" \
        "$method" \
        "${BASE_DIR}/Paper_Figures/dropout_sparsity/${method}" \
        "pearson,spearman" \
        "" \
        "dropout_keep_performance"
done

## Dropout single sample scatter plot: one row of 5 scatters (k = 0.3, 0.5, 0.7, 0.9, 1),
## trans and norm fixed so dropout is the only thing that changes
folder_name="HCA"
sample_name="HSB5871"
norm="1000000"
trans="sqrt+1"
method="Transformer_denoise"
for metric in pearson spearman; do
    Rscript ../One_Shifting/R/figures/sample_scatter_dropout.R \
        "$BASE_DIR" "$folder_name" "$sample_name" "$method" "$metric" "$trans" "$norm" \
        "${BASE_DIR}/Paper_Figures/dropout_sparsity/sample_eg/${sample_name}_INPUT_ATAC_${method}_${metric}_trans_${trans}_norm_${norm}_dropout_scatter.png" \
        "${BASE_DIR}/Paper_Figures/dropout_sparsity/${method}/dropout_sparsity_performance_${method}_sample_level.csv"
done


# MLP
Rscript ../One_Shifting/R/figures/combine_prediction_tasks.R \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results" \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results/Paper_Figures/prediction_each_sample"

Rscript ../One_Shifting/R/figures/average_prediction_bubble_plot.R \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results" \
    "/dcs11/hongkai/data/yhu1/One_Shifting_Results/Paper_Figures/prediction/avg_bubble"
   

# Spatial
tsv="../One_Shifting/data/spatial_input_sample_pairs.tsv"
Rscript ../One_Shifting/R/figures/average_rna_atac_bubble_plot.R \
    "$BASE_DIR" \
    "$tsv" \
    "all" \
    "col" \
    "${BASE_DIR}/Paper_Figures/spatial"

Rscript ../One_Shifting/R/figures/run_paper_figure_spatial_baseline_vs_ShiftFormer_grid.R \
    "$BASE_DIR" \
    "spatial" \
    "ShiftFormer" \
    "${BASE_DIR}/Paper_Figures/baseline_compare_spatial" \
    "pearson,spearman" \
    "$tsv"
