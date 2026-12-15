select_best_norm_mlp <- function(csv_path, space, mean_type, out_path) {
    # MLP / Transformer prediction tasks have no residual (no ORIG correlation baseline), so the
    # only criterion is absolute performance: within each input transformation, rank the
    # normalizations by Pearson and by Spearman at the same time (combined rank), ties broken
    # by the larger Pearson + Spearman.
    #
    # mean_type = defined           -> mean_pearson_defined / mean_spearman_defined
    #                                  (undefined gene correlations excluded)
    # mean_type = undefined_as_zero -> mean_pearson_all_undefined_as_zero / ..._spearman_...
    #                                  (undefined gene correlations counted as 0)
    # Load Libraries
    suppressPackageStartupMessages({
        library(dplyr)
    })

    cols <- switch(mean_type,
        defined = c("mean_pearson_defined", "mean_spearman_defined"),
        undefined_as_zero = c("mean_pearson_all_undefined_as_zero", "mean_spearman_all_undefined_as_zero"),
        stop("mean_type must be defined or undefined_as_zero, got '", mean_type, "'"))

    df <- read.csv(csv_path, colClasses = c(input_norm = "character", input_trans = "character"))
    absent <- setdiff(c("space", "input_trans", "input_norm", cols), colnames(df))
    if (length(absent)) stop(csv_path, " is missing column(s): ", paste(absent, collapse = ", "))
    df <- df[df$space == space, , drop = FALSE]
    if (nrow(df) == 0) stop(csv_path, " has no rows with space = ", space)

    result <- df %>%
        transmute(
            REP1_trans = input_trans,
            REP1_norm = input_norm,
            pearson_mean = .data[[cols[1]]],
            spearman_mean = .data[[cols[2]]]
        ) %>%
        group_by(REP1_trans) %>%
        mutate(
            pearson_rank = rank(-pearson_mean, ties.method = "min", na.last = "keep"),
            spearman_rank = rank(-spearman_mean, ties.method = "min", na.last = "keep"),
            combined_rank = pearson_rank + spearman_rank,
            tiebreaker = -(pearson_mean + spearman_mean)
        ) %>%
        arrange(REP1_trans, combined_rank, tiebreaker)

    print(result %>% select(REP1_trans, REP1_norm, pearson_mean, pearson_rank, spearman_mean, spearman_rank, combined_rank), n = Inf)

    best <- result %>%
        filter(!is.na(combined_rank)) %>%
        group_by(REP1_trans) %>%
        slice(1)

    best_out <- best %>%
        ungroup() %>%
        select(REP1_trans, REP1_norm, pearson_mean, pearson_rank, spearman_mean, spearman_rank, combined_rank)

    write.csv(best_out, out_path, row.names = FALSE)

    return(out_path)
}
