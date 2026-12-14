# Week 02 - Mathematics & Statistics for ML: Study-time Statistics

## Data provenance
Self-created synthetic sample: 8 paired values of daily study hours and quiz marks. No external dataset or download is used.

```
study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
quiz_marks  = [42, 48, 55, 62, 68, 74, 81, 88]
```

## Dependencies
Python 3.9+, `numpy`, `matplotlib` (see `requirements.txt`).

## How to run
```bash
pip install -r requirements.txt
python study_stats.py | tee outputs/output.txt
python walkthrough.py | tee outputs/walkthrough_output.txt
```
Outputs: `outputs/output.txt`, `outputs/walkthrough_output.txt`, `outputs/loss_plot.png`.

## Variance convention
Both are reported and labelled: **population** variance (ddof=0, divide by n) and **sample** variance (ddof=1, divide by n-1). Correlation uses the population convention for both covariance and standard deviations (the n cancels, so the result is the same either way).

## Calculation steps (study hours)
- Mean = sum / n = 22.5 / 8 = **2.8125**
- Median = average of 4th and 5th sorted values = (2.5 + 3.0) / 2 = **2.75**
- Population variance = mean of squared deviations from the mean = **1.5586**
- Sample variance = sum of squared deviations / (n-1) = **1.7812**
- Std dev (population / sample) = **1.2484 / 1.3346**
- Dot product of [1,2,3] and [4,5,6] = 1*4 + 2*5 + 3*6 = **32**
- Covariance (population / sample) = **18.6406 / 21.3036**
- Correlation(hours, marks) = covariance / (std_x * std_y) = **0.995**

## Actual results

| Test | Mean | Median | Pop. variance |
|---|---|---|---|
| Original hours | 2.8125 | 2.75 | 1.5586 |
| Outlier (5.0 -> 25.0) | 5.3125 | 2.75 | 56.2461 |

| Learning rate | First loss | Loss after 50 iterations | Result |
|---|---|---|---|
| 0.01 | 4417.75 | 80.1 | Decreasing steadily (converging) |
| 0.1 | 4417.75 | 1,804,000 (1.8e6) | Diverging |

![Loss vs iteration](outputs/loss_plot.png)

## Key observations
1. **Outlier:** changing one value from 5.0 to 25.0 moved the mean from 2.8125 to 5.3125 and the population variance from 1.56 to 56.25 (about 36x), while the median stayed at 2.75. The median depends only on rank order, so it is robust; the mean and variance depend on the actual values, so they are sensitive. The outlier also dropped the correlation from 0.995 to 0.682.
2. **Constant vector:** `[5]*8` has std dev 0, so correlation would divide by zero. `safe_corr` checks for this and returns `None` ("undefined") instead of crashing or producing NaN.
3. **Gradient descent:** with lr=0.01 the loss falls steadily; with lr=0.1 each step overshoots the minimum and the loss grows every iteration. The step size is too large for this unscaled data (hours up to 5 make the gradient large). Standardising the inputs or using a smaller learning rate would fix it. Note that lr=0.01 had not fully converged after 50 iterations (loss 80.1); more iterations would reduce it further.
4. **Correlation is not causation:** a correlation of 0.995 shows hours and marks rise together in this synthetic sample. It does not show that studying causes the marks (other factors, such as prior knowledge, could play a role).

## Files
- `study_stats.py` - main script
- `walkthrough.py` - Sheet 3 walkthrough reproduction
- `outputs/output.txt` - actual program output
- `outputs/walkthrough_output.txt` - walkthrough output
- `outputs/loss_plot.png` - loss vs iteration plot
- `requirements.txt` - dependencies
