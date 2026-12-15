plot_summary_bubble_table_mlp <- function(csv_path, subtitle = NULL) {
    # Performance-only version of plot_summary_bubble_table() for the MLP / Transformer
    # prediction tasks: same bubble layout (y = transformation, x = method | data_type | metric,
    # size = rank within the column, colour = mean performance, left bar = average rank), but
    # no residual panel, because these tasks have no residual.
    # Load Libraries
    suppressPackageStartupMessages({
        library(ggplot2)
        library(dplyr)
        library(tidyr)
        library(RColorBrewer)
        library(cowplot)
    })

    base_path <- sub("\\.csv$", "", csv_path)
    df <- read.csv(csv_path, colClasses = c(norm = "character"))
    if (nrow(df) == 0) stop("No rows in ", csv_path)

    x_combinations <- df %>%
        select(method, data_type, metric) %>%
        distinct() %>%
        arrange(data_type, method, metric) %>%
        mutate(x_id = row_number())

    df <- df %>%
        left_join(x_combinations, by = c("method", "data_type", "metric"))

    df <- df %>%
        group_by(x_id) %>%
        mutate(rank_perf = rank(-mean_performance, ties.method = "average")) %>%
        ungroup()

    avg_rank_perf <- df %>%
        group_by(trans) %>%
        summarise(avg_rank = mean(rank_perf, na.rm = TRUE))

    # Order: best (smallest avg_rank) on top
    perf_order <- avg_rank_perf %>% arrange(avg_rank) %>% pull(trans) %>% as.character()

    df_perf <- df %>% mutate(trans = factor(trans, levels = rev(perf_order)))
    avg_rank_perf$trans <- factor(avg_rank_perf$trans, levels = rev(perf_order))

    avg_rank_perf <- avg_rank_perf %>%
        mutate(bar_len = max(avg_rank) - avg_rank + min(avg_rank))

    # Order x-axis: all pearson columns first, then all spearman columns (same task order in both)
    perf_x_order <- x_combinations %>%
        arrange(factor(metric, levels = c("pearson", "spearman")), data_type, method) %>%
        pull(x_id)

    x_labels_df <- x_combinations %>%
        mutate(label = paste(method, data_type, metric, sep = " | "))
    perf_x_labels <- x_labels_df$label[match(perf_x_order, x_labels_df$x_id)]
    df_perf$x_id <- factor(df_perf$x_id, levels = perf_x_order)

    p1_main <- ggplot(df_perf, aes(x = x_id, y = trans)) +
        scale_y_discrete(labels = trans_labels) +
        geom_point(aes(size = rank_perf, color = mean_performance), alpha = 0.9) +
        geom_text(aes(label = norm), size = 2.2, vjust = 2.6, color = "grey30") +
        scale_size_continuous(
            name = "Rank\n(smaller = better)",
            range = c(12, 1.5),
            guide = guide_legend(order = 2)
        ) +
        scale_color_viridis_c(
            name = "Mean Performance\n(larger = better)",
            option = "D", direction = 1,
            guide = guide_colorbar(order = 1)
        ) +
        scale_x_discrete(labels = perf_x_labels) +
        theme_minimal() +
        theme(
            axis.text.x = element_text(angle = 45, hjust = 1, size = 8),
            axis.text.y = element_text(size = 10),
            panel.grid.major = element_line(color = "grey90"),
            panel.grid.minor = element_blank(),
            legend.position = "right",
            plot.title = element_text(hjust = 0.5, face = "bold"),
            plot.subtitle = element_text(hjust = 0.5, size = 9)
        ) +
        labs(x = "Method Combination", y = "Transformation",
             title = "Mean Performance (best norm per transformation)",
             subtitle = subtitle)

    p1_bar <- ggplot(avg_rank_perf, aes(x = bar_len, y = trans)) +
        geom_bar(stat = "identity", fill = "steelblue", width = 0.7) +
        scale_x_reverse() +
        theme_minimal() +
        theme(
            axis.text.y = element_blank(), axis.title.y = element_blank(),
            axis.ticks.y = element_blank(), axis.text.x = element_blank(),
            axis.title.x = element_blank(), axis.ticks.x = element_blank(),
            panel.grid = element_blank()
        )

    plot1 <- plot_grid(p1_bar, p1_main, nrow = 1, rel_widths = c(0.15, 0.85),
                       align = "h", axis = "tb")

    ggsave(paste0(base_path, "_performance.png"), plot1,
           width = 14, height = 10, dpi = 300)
    write.csv(df, paste0(base_path, "_table_df.csv"), row.names = FALSE)
    write.csv(avg_rank_perf, paste0(base_path, "_avg_rank_perf.csv"), row.names = FALSE)

    cat("Plots saved!\n")
}
