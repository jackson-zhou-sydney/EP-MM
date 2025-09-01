
# Timing experiments for scalability - plots

library(tidyverse)

load("binom/results/scalability.RData")
binom_df <- scalability_df_summary

load("zip/results/scalability.RData")
zip_df <- scalability_df_summary

combined_df <- rbind(binom_df, zip_df) |> 
  mutate(model = factor(model, levels = c("zip", "binom")),
         method = ifelse(method == "EP", "EP", "EP-NS"),
         method = factor(method, levels = c("EP", "EP-NS")))

scalability_plot <- ggplot(combined_df, aes(x = L, y = mean_sec)) +
  geom_line(aes(linetype = method), linewidth = 0.75) +
  facet_wrap(~model, scales = "free", labeller = as_labeller(c("binom" = "Binomial regression", "zip" = "Zero-inflated Poisson regression"))) +
  labs(x = "Number of groups", y = "Time (s)", linetype = "Method") +
  theme_bw() +
  theme(legend.position = "top",
        strip.background = element_blank())

ggsave("scalability_plot.png", scalability_plot, width = 15, height = 6, units = "cm", dpi = 300)
