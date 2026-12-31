# Statistical Hypothesis Testing for PROM02 Chapter 4
# Paired comparison of Approach 1 (Baseline) vs Approach 2 (K-Means + TOPSIS)
# Uses McNemar's test for paired binary outcomes and Wilcoxon signed-rank tests
# for continuous metrics across n = 48 matched scenarios.

df <- read.csv("data/processed/simulation_48_scenarios.csv", stringsAsFactors = FALSE)

m1 <- df[df$approach == "APPROACH_1_BASELINE", ]
m2 <- df[df$approach == "APPROACH_2_TOPSIS", ]

# Align strictly by scenario_id
m1 <- m1[order(m1$scenario_id), ]
m2 <- m2[order(m2$scenario_id), ]
stopifnot(all(m1$scenario_id == m2$scenario_id))

cat("=== PROM02 PAIRED STATISTICAL TESTS (n = 48 Scenarios) ===\n\n")

# 1. Safety Compliance (Binary, Paired -> McNemar's Test)
tab_safety <- table(
  M1 = factor(m1$safety_compliant, levels = c("False", "True")),
  M2 = factor(m2$safety_compliant, levels = c("False", "True"))
)
test_safety <- mcnemar.test(tab_safety)
cat("1. Safety & Usability Compliance (McNemar's Test):\n")
print(tab_safety)
cat(sprintf("   chi-squared = %.4f, p-value = %.6g\n\n", test_safety$statistic, test_safety$p.value))

# 2. Dining Group-Capacity Fit (Binary, Paired -> McNemar's Test)
tab_cap <- table(
  M1 = factor(m1$dining_capacity_fit, levels = c("False", "True")),
  M2 = factor(m2$dining_capacity_fit, levels = c("False", "True"))
)
test_cap <- mcnemar.test(tab_cap)
cat("2. Dining Group Capacity Match (McNemar's Test):\n")
print(tab_cap)
cat(sprintf("   chi-squared = %.4f, p-value = %.6g\n\n", test_cap$statistic, test_cap$p.value))

# 3. Schedule Overrun in Non-Extreme Weather (Continuous -> Paired Wilcoxon)
non_ext <- m1$is_extreme_weather == "False"
test_overrun <- wilcox.test(
  m1$schedule_overrun_min[non_ext],
  m2$schedule_overrun_min[non_ext],
  paired = TRUE,
  exact = FALSE
)
cat("3. Schedule Overrun Minutes, Non-Extreme Weather (Paired Wilcoxon):\n")
cat(sprintf(
  "   M1 mean = %.2f min | M2 mean = %.2f min | V = %.1f, p-value = %.6g\n\n",
  mean(m1$schedule_overrun_min[non_ext]),
  mean(m2$schedule_overrun_min[non_ext]),
  test_overrun$statistic,
  test_overrun$p.value
))

# 4. Bike Parking Capacity Near Top Dining Venue (Continuous -> Paired Wilcoxon)
test_parking <- wilcox.test(
  m2$dining_bike_parking,
  m1$dining_bike_parking,
  paired = TRUE,
  exact = FALSE
)
cat("4. Bike Parking Slots Near Top Dining Venue (Paired Wilcoxon):\n")
cat(sprintf(
  "   M1 mean = %.1f | M2 mean = %.1f | V = %.1f, p-value = %.6g\n\n",
  mean(m1$dining_bike_parking),
  mean(m2$dining_bike_parking),
  test_parking$statistic,
  test_parking$p.value
))

# 5. Export summary test table to CSV for direct citation in Chapter 4
results_tbl <- data.frame(
  Metric = c(
    "Safety & Usability Compliance",
    "Dining Group Capacity Match",
    "Schedule Overrun (Non-Extreme)",
    "Nearby Bike Parking Slots"
  ),
  Test = c("McNemar", "McNemar", "Wilcoxon Signed-Rank", "Wilcoxon Signed-Rank"),
  M1_Value = c(
    sprintf("%.2f%%", mean(m1$safety_compliant == "True") * 100),
    sprintf("%.2f%%", mean(m1$dining_capacity_fit == "True") * 100),
    sprintf("%.2f min", mean(m1$schedule_overrun_min[non_ext])),
    sprintf("%.1f slots", mean(m1$dining_bike_parking))
  ),
  M2_Value = c(
    sprintf("%.2f%%", mean(m2$safety_compliant == "True") * 100),
    sprintf("%.2f%%", mean(m2$dining_capacity_fit == "True") * 100),
    sprintf("%.2f min", mean(m2$schedule_overrun_min[non_ext])),
    sprintf("%.1f slots", mean(m2$dining_bike_parking))
  ),
  P_Value = c(
    signif(test_safety$p.value, 4),
    signif(test_cap$p.value, 4),
    signif(test_overrun$p.value, 4),
    signif(test_parking$p.value, 4)
  )
)
write.csv(results_tbl, "data/processed/r_hypothesis_tests.csv", row.names = FALSE)
cat("Exported: data/processed/r_hypothesis_tests.csv\n")