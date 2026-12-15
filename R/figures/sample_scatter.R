library(readr)
library(dplyr)
library(ggplot2)
library(hexbin)

args <- commandArgs(trailingOnly = TRUE)
data_path <- args[1]
png_file <- args[2]
method <- args[3]
norm <- args[4]
trans <- args[5]
sample_name <- args[6]

df <- read_csv(data_path, show_col_types = FALSE) %>%
    transmute(
        gene = Value,
        x = as.numeric(ORIG),
        y = as.numeric(VAE)
    ) %>%
    filter(is.finite(x), is.finite(y)) %>%
    mutate(
        residual = x - y,
        position = case_when(
            residual < 0 ~ "above",
            residual > 0 ~ "below",
            TRUE ~ "on"
        )
    )

x_mean <- mean(df$y)
input_mean <- mean(df$x)
delta_mean <- mean(df$y - df$x)

n_above <- sum(df$position == "above")
n_below <- sum(df$position == "below")
n_on <- sum(df$position == "on")
above_percentage <- 100 * n_above / nrow(df)
below_percentage <- 100 * n_below / nrow(df)

subtitle_text <- paste0(
    "Preprocessing: library-size normalization to ", norm, " followed by ", trans, "\n",
    "Evaluation: inverse-transformed normalized counts\n",
    "Mean r_recon: ", sprintf("%.4f", x_mean),
    "  |  Mean r_input: ", sprintf("%.4f", input_mean),
    "  |  Mean \u0394r: ", sprintf("%.4f", delta_mean), "\n",
    "Above the 45\u00B0 line: ", format(n_above, big.mark = ","), " (", sprintf("%.2f%%", above_percentage), ")",
    "  |  Below the 45\u00B0 line: ", format(n_below, big.mark = ","), " (", sprintf("%.2f%%", below_percentage), ")",
    "  |  On line: ", format(n_on, big.mark = ",")
)


p <- ggplot(df, aes(x = x, y = y)) +
    geom_hex(bins = 60) +
    scale_x_continuous(limits = c(-0.1, 1.0)) +
    scale_y_continuous(limits = c(-0.1, 1.0)) + 
    geom_abline(
        slope = 1,
        intercept = 0,
        color = "grey35",
        linewidth = 0.7,
        linetype = "dashed"
    ) +
    scale_fill_gradientn(
        colours = c(
            "#5271AE",
            "#70ACDE",
            "#F5CC7D",
            "#FFA660",
            "#D85B59"
        ),
        name = "Gene count"
    ) +
    coord_fixed(
        ratio = 1,
        expand = FALSE
    ) +
    labs(
        title = paste0("Gene-wise ", method, " Correlations for ", sample_name),
        subtitle = subtitle_text,
        x = expression(r[input]),
        y = expression(r[recon])
    ) +
    theme_classic(base_size = 12) +
    theme(
        plot.title = element_text(
            size = 15,
            face = "bold",
            margin = margin(b = 4)
        ),
        plot.subtitle = element_text(
            size = 9.5,
            lineheight = 1.15,
            color = "grey25",
            margin = margin(b = 8)
        ),
        axis.title = element_text(size = 11),
        legend.title = element_text(size = 10),
        legend.text = element_text(size = 9),
        legend.key.height = unit(1.4, "cm"),
        plot.margin = margin(8, 8, 6, 8)
    )

dir.create(
    dirname(png_file),
    recursive = TRUE,
    showWarnings = FALSE
)

ggsave(
    png_file,
    p,
    width = 7.2,
    height = 5.8,
    units = "in",
    dpi = 400,
    bg = "white"
)

cat("Saved:\n", png_file, "\n")