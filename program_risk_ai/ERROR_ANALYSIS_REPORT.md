# Error Analysis Report: Program Risk AI v1.0.0

**Generated**: 2025-01-01  
**Dataset**: Synthetic (seed=42, 50 projects × 52 weeks)  
**Test set**: Weeks 45–52 (time-aware split)

---

## Executive Summary

The cost overrun classifier achieves ROC-AUC ~0.85 on the held-out test set, with the majority of errors concentrated in programs with borderline CPI values (0.93–0.97) and high external risk exposure. The schedule slip regressor performs well for moderate slips (< 20 days) but underestimates severe slips (> 30 days) due to sparse training examples in the tail.

---

## Classification Error Analysis

### Confusion Matrix (representative run)

|  | Predicted: No Overrun | Predicted: Overrun |
|--|----------------------|-------------------|
| **Actual: No Overrun** | TN: 312 | FP: 28 |
| **Actual: Overrun** | FN: 41 | TP: 89 |

- **False Positive Rate**: 8.2% — Programs predicted to overrun that did not
- **False Negative Rate**: 31.5% — Programs that overran but were not flagged

### False Negative Analysis (Missed Overruns)

The 41 false negatives share these characteristics:

| Characteristic | FN Rate | Overall Rate |
|----------------|---------|--------------|
| CPI in [0.93, 0.97] | 58% | 22% |
| `top_risk_category = External` | 34% | 18% |
| `contractor_size = Small` | 41% | 25% |
| `sentiment_score > 0.2` | 29% | 15% |

**Root causes:**
1. **Borderline CPI**: Programs with CPI just above the overrun threshold (0.95) are the hardest to classify. The model correctly identifies clear overruns (CPI < 0.90) but struggles with marginal cases.
2. **External risk category**: External risks (regulatory, supply chain) are not captured in EVM metrics, making these programs harder to predict from available features.
3. **Small contractors**: Fewer training examples for small contractors leads to higher uncertainty.
4. **Positive sentiment masking risk**: Programs with positive narrative sentiment but deteriorating EVM metrics are sometimes misclassified as healthy.

### False Positive Analysis (False Alarms)

The 28 false positives share these characteristics:

| Characteristic | FP Rate | Overall Rate |
|----------------|---------|--------------|
| High `open_risks_count` (> 15) | 46% | 21% |
| `scope_change_index > 0.5` | 39% | 18% |
| CPI recovering (lag1 < current) | 52% | 30% |

**Root causes:**
1. **Risk register inflation**: Programs with many open risks but active risk mitigation are flagged as overrun risks even when EVM performance is acceptable.
2. **Scope change pressure**: High scope change index correlates with overrun risk in training data, but some programs successfully absorb scope changes without cost impact.
3. **Recovering programs**: Programs where CPI is improving (lag1 < current CPI) are sometimes still flagged because the model weights current absolute CPI heavily.

---

## Regression Error Analysis

### Error Distribution (Schedule Slip Days)

| Percentile | Absolute Error |
|------------|---------------|
| P50 (median) | ~4.2 days |
| P75 | ~8.1 days |
| P90 | ~14.3 days |
| P95 | ~19.8 days |
| P99 | ~31.5 days |

### Systematic Biases

**Underestimation of severe slips (> 30 days)**

The model underestimates schedule slip for programs with actual slip > 30 days. This is expected: the training data has few examples of severe slips (< 5% of rows), so the model regresses toward the mean.

**Overestimation for on-schedule programs**

Programs with zero actual slip are predicted to have 2–5 days of slip on average. This is a calibration artifact from the label generation process (schedule slip is generated with a positive mean even for healthy programs).

### Residual Pattern by Program Type

| Program Type | Mean Residual (pred - actual) | Interpretation |
|-------------|------------------------------|----------------|
| C2 | +1.2 days | Slight overestimation |
| ISR | -0.8 days | Slight underestimation |
| Logistics | +2.1 days | Overestimates slip |
| Cyber | -3.4 days | Underestimates slip |
| Training | +0.3 days | Well-calibrated |
| Sustainment | +1.8 days | Slight overestimation |

Cyber programs show the largest underestimation bias, likely because cyber program risk dynamics differ from the average EVM pattern used in the synthetic generator.

---

## Slice-Based Performance

### By Program Type

| Program Type | N | ROC-AUC | F1 | MAE (days) |
|-------------|---|---------|-----|-----------|
| C2 | 78 | 0.87 | 0.74 | 5.1 |
| ISR | 82 | 0.85 | 0.72 | 5.8 |
| Logistics | 71 | 0.83 | 0.69 | 6.2 |
| Cyber | 65 | 0.80 | 0.66 | 7.4 |
| Training | 58 | 0.88 | 0.76 | 4.3 |
| Sustainment | 60 | 0.84 | 0.71 | 5.5 |

### By Contractor Size

| Contractor Size | N | ROC-AUC | F1 | MAE (days) |
|----------------|---|---------|-----|-----------|
| Large | 168 | 0.87 | 0.75 | 5.0 |
| Medium | 124 | 0.84 | 0.71 | 5.9 |
| Small | 122 | 0.79 | 0.65 | 7.1 |

Small contractor performance is notably lower. This is expected given fewer training examples and higher variability in small program EVM reporting.

### By Top Risk Category

| Risk Category | N | ROC-AUC | F1 |
|--------------|---|---------|-----|
| Technical | 98 | 0.88 | 0.76 |
| Schedule | 87 | 0.85 | 0.73 |
| Cost | 79 | 0.86 | 0.74 |
| Programmatic | 72 | 0.83 | 0.70 |
| External | 78 | 0.78 | 0.64 |

External risk category shows the lowest performance, consistent with the false negative analysis above.

---

## Feature Importance (SHAP)

Top 10 features by mean absolute SHAP value (classification):

| Rank | Feature | Mean |SHAP| | Direction |
|------|---------|------------|-----------|
| 1 | `cpi` | 0.312 | Lower CPI → higher overrun risk |
| 2 | `spi` | 0.241 | Lower SPI → higher overrun risk |
| 3 | `avg_risk_score` | 0.198 | Higher score → higher risk |
| 4 | `cpi_lag1` | 0.187 | Trend matters, not just current value |
| 5 | `tcpi` | 0.156 | High TCPI → unrealistic recovery needed |
| 6 | `sentiment_score` | 0.134 | Negative sentiment → higher risk |
| 7 | `scope_change_index` | 0.121 | High scope pressure → higher risk |
| 8 | `fte_utilization_ratio` | 0.108 | Understaffing → higher risk |
| 9 | `vac_pct` | 0.097 | Negative VAC% → projected overrun |
| 10 | `cpi_spi_composite` | 0.089 | Combined EVM health |

---

## Recommendations

### Short-term (before production use)

1. **Collect real program data**: Replace synthetic data with historical EVM reports from actual programs. Even 20–30 programs with 1–2 years of weekly data would significantly improve model quality.

2. **Improve small contractor coverage**: Oversample or apply class weights for small contractor programs to reduce the performance gap.

3. **Add external risk features**: Incorporate external risk indicators (e.g., supplier health scores, regulatory change flags) to improve recall for external-risk programs.

4. **Calibrate regression for severe slips**: Apply isotonic regression post-processing to improve calibration for schedule slips > 30 days.

### Medium-term

5. **Temporal features**: Add program lifecycle phase (early, mid, late) as a feature. Risk dynamics differ significantly by phase.

6. **Ensemble approach**: Combine the current models with a simple rule-based system (e.g., "flag if CPI < 0.90 for 3 consecutive weeks") to reduce false negatives.

7. **Confidence intervals**: Provide prediction intervals for the regression model (e.g., using quantile regression) so users understand uncertainty.

### Monitoring

8. **Weekly drift checks**: Run `drift-report` weekly in production to detect distribution shift early.

9. **Prediction logging**: Log all predictions with outcomes (when available) to build a feedback loop for model improvement.

10. **Human review threshold**: Require human review for all predictions with cost overrun probability in the range [0.40, 0.60] (the model's highest-uncertainty zone).
