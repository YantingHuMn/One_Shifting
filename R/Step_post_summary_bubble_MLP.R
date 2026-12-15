source("../One_Shifting/R/select_best_norm_MLP.R")

# One task folder (MLP_* or Transformer_*) -> best norm per transformation -> rows appended to
# the bubble summary CSV. One row per (trans, metric); metric = pearson and spearman, both
# taken at the SAME best norm (chosen by Pearson and Spearman together).
#
# args: method data_type compare_csv space mean_type best_norm_out out_csv trans_factors...

args <- commandArgs(trailingOnly = TRUE)
method <- args[1]
data_type <- args[2]
csv_path <- args[3]
space <- args[4]
mean_type <- args[5]
best_norm_out <- args[6]
out_csv <- args[7]
trans_factors <- args[8:length(args)]

best_norm_path <- select_best_norm_mlp(csv_path, space, mean_type, best_norm_out)
best_norm <- read.csv(best_norm_path, colClasses = c(REP1_norm = "character"))
cat(sprintf("[INFO] method=%s, data_type=%s, space=%s, mean_type=%s\n", method, data_type, space, mean_type))

results <- data.frame()

for (trans_val in trans_factors) {
    row <- best_norm[best_norm$REP1_trans == trans_val, ]
    if (nrow(row) == 0) {
        cat(sprintf("  [SKIP] No norm found for trans=%s\n", trans_val))
        next
    }
    row <- row[1, ]

    for (metric in c("pearson", "spearman")) {
        results <- rbind(results, data.frame(
            method = method,
            data_type = data_type,
            metric = metric,
            trans = trans_val,
            norm = as.character(row$REP1_norm),
            mean_performance = round(row[[paste0(metric, "_mean")]], 6),
            mean_type = mean_type,
            stringsAsFactors = FALSE
        ))
    }
}

if (nrow(results) > 0) {
    write_header <- !file.exists(out_csv)
    write.table(results, out_csv, append = TRUE, sep = ",",
                row.names = FALSE, col.names = write_header, quote = FALSE)
    cat(sprintf("[SAVE] %s written to: %s\n",
                ifelse(write_header, "Created", "Appended"), out_csv))
} else {
    cat("[WARNING] No results to write\n")
}
