# Math labels for the transformation axis of bubble plots (x = count).
# Usage: + scale_y_discrete(labels = trans_labels); unknown names are shown as they are.
TRANS_LABEL_MATH <- c(
    "no_trans"      = "italic(x)",
    "count+1"       = "italic(x) + 1",
    "sqrt"          = "sqrt(italic(x))",
    "sqrt+1"        = "sqrt(italic(x) + 1)",
    "log2"          = "log[2](italic(x) + 1)",
    "log2(count+2)" = "log[2](italic(x) + 2)"
)

trans_labels <- function(breaks) {
    breaks <- as.character(breaks)
    txt <- ifelse(breaks %in% names(TRANS_LABEL_MATH), TRANS_LABEL_MATH[breaks], sprintf('"%s"', breaks))
    parse(text = txt)
}
