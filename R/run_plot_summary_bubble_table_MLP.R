source("../One_Shifting/R/plot_summary_bubble_table_MLP.R")

args <- commandArgs(trailingOnly = TRUE)

csv_path <- args[1]

if (length(args) >= 2) {
    plot_summary_bubble_table_mlp(csv_path, args[2])
} else {
    plot_summary_bubble_table_mlp(csv_path)
}
