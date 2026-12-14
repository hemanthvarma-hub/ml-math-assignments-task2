# Week 02 – Mathematics & Statistics for Machine Learning: Study-time Statistics

Practical assignment: descriptive statistics, dot product, covariance/correlation,
outlier and constant-vector tests, and gradient descent with two learning rates.

## Folder structure

```
week-02/
├── stats_lab.py              # independent task (main script)
├── requirements.txt
├── README.md
├── outputs/
│   ├── output.txt            # captured console output
│   ├── terminal_screenshot.png
│   └── loss_plot.png         # loss vs iteration (lr = 0.01 and 0.1)
└── walkthrough/              # reproduction of Sheet 3 walkthrough
    ├── walkthrough.py
    └── outputs/ (output.txt, terminal_screenshot.png, walkthrough_loss.png)
```

## How to run

```bash
pip install -r requirements.txt
python stats_lab.py                # writes outputs/loss_plot.png
python walkthrough/walkthrough.py  # baseline walkthrough
```

## Dependencies

Python 3.9+, NumPy, Matplotlib (see `requirements.txt`).

## Data provenance

Self-created synthetic sample of 8 paired values (no external files):
`study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`,
`quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]`.

## Variance convention

Both are reported: **population variance (ddof = 0)**, dividing by n, and
**sample variance (ddof = 1)**, dividing by n − 1. Correlation uses population
covariance and population standard deviations (the n cancels, so the result
equals the sample version).

## Calculation steps

1. Mean = Σx / n; median = middle value of the sorted data (average of the two middle values for n = 8).
2. Population variance = Σ(x − mean)² / n; sample variance = Σ(x − mean)² / (n − 1); std = √variance.
3. Dot product = Σ xᵢ·yᵢ.
4. Covariance = Σ(x − x̄)(y − ȳ) / n; correlation = covariance / (σx · σy).
5. Gradient descent on y = w·x + b with MSE loss: w ← w − lr·∂L/∂w, b ← b − lr·∂L/∂b, 50 iterations from w = b = 0.

## Results (from `outputs/output.txt`)

| Quantity | study_hours | quiz_marks |
|---|---|---|
| Mean | 2.8125 | 64.75 |
| Median | 2.75 | 65.0 |
| Variance (population) | 1.5586 | 225.1875 |
| Variance (sample) | 1.7812 | 257.3571 |
| Std (population) | 1.2484 | 15.0062 |
| Std (sample) | 1.3346 | 16.0424 |

- Dot product = **1606.0**
- Covariance = 18.6406 (population) / 21.3036 (sample)
- Correlation = **0.9950**

## Key observations

**1. Outlier test (5.0 → 25.0).** The mean jumped from 2.8125 to 5.3125 and the
population variance from 1.56 to 56.25, while the median stayed at 2.75. The
correlation with marks also fell from 0.995 to 0.682. Mean and variance are
sensitive to a single extreme value; the median is robust. The outlier also
weakens the apparent linear relationship.

**2. Constant vector test ([5]×8).** Mean = median = 5 and variance = std = 0.
Correlation would divide by zero (0 in the denominator), so the code returns
"undefined" instead of crashing or producing NaN.

**3. Gradient descent (the observed error).**
- lr = 0.01: loss falls from 4417.75 to 80.10 after 50 iterations (w ≈ 18.5, b ≈ 9.45) and is still converging toward the least-squares solution (w ≈ 11.96, b ≈ 31.11).
- lr = 0.1: loss **diverges**, rising from 4417.75 to about 1.8 × 10⁶. The step size is too large for unscaled features, so each update overshoots the minimum by more than it corrects. Standardising x or lowering the learning rate would fix this.

**4. Correlation is not causation.** The correlation of 0.995 shows study hours
and marks move together in this small synthetic sample, but it does not prove
that studying causes higher marks. Other factors (prior knowledge, sleep,
study quality) could contribute, and 8 points is a very small sample.

See `outputs/loss_plot.png` for the loss-vs-iteration plot.
