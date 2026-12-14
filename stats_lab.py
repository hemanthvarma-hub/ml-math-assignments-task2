"""Week 02 - Mathematics & Statistics for ML: Study-time Statistics.

Independent task: descriptive statistics, dot product, covariance/correlation,
outlier test, constant-vector test and gradient descent with two learning rates.
Variance convention: BOTH population (ddof=0) and sample (ddof=1) are reported.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)

# Self-created synthetic data (8 paired observations)
study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)


def summary(v):
    """Mean, median, population/sample variance and standard deviation."""
    return {
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "var_population": float(np.var(v, ddof=0)),
        "var_sample": float(np.var(v, ddof=1)),
        "std_population": float(np.std(v, ddof=0)),
        "std_sample": float(np.std(v, ddof=1)),
    }


def dot(a, b):
    """Manual dot product: sum of element-wise products."""
    return float(sum(ai * bi for ai, bi in zip(a, b)))


def covariance(a, b, ddof=0):
    return float(np.sum((a - a.mean()) * (b - b.mean())) / (len(a) - ddof))


def correlation(a, b):
    """Pearson correlation. Returns None if either vector is constant (std = 0)."""
    sa, sb = np.std(a), np.std(b)
    if sa == 0 or sb == 0:
        return None  # undefined: division by zero
    return covariance(a, b) / (sa * sb)


def show(title, d):
    print(f"\n--- {title} ---")
    for k, v in d.items():
        print(f"{k:>16}: {v:.4f}")


def gradient_descent(x, y, lr, iters=50):
    """Fit y = w*x + b by minimising MSE. Returns w, b and the loss history."""
    w = b = 0.0
    losses = []
    for _ in range(iters):
        err = w * x + b - y
        loss = float(np.mean(err ** 2))
        losses.append(loss)
        if not np.isfinite(loss):
            break
        w -= lr * 2 * np.mean(err * x)
        b -= lr * 2 * np.mean(err)
    return w, b, losses


def main():
    print("study_hours:", study_hours.tolist())
    print("quiz_marks :", quiz_marks.tolist())

    # 1. Descriptive statistics
    show("study_hours summary", summary(study_hours))
    show("quiz_marks summary", summary(quiz_marks))

    # 2. Dot product, covariance, correlation
    print("\n--- Dot product / covariance / correlation ---")
    print(f"dot(study_hours, quiz_marks)  = {dot(study_hours, quiz_marks):.2f}")
    print(f"covariance (population)       = {covariance(study_hours, quiz_marks):.4f}")
    print(f"covariance (sample)           = {covariance(study_hours, quiz_marks, 1):.4f}")
    print(f"correlation (manual)          = {correlation(study_hours, quiz_marks):.4f}")
    print(f"correlation (np.corrcoef)     = {np.corrcoef(study_hours, quiz_marks)[0, 1]:.4f}")

    # 3. Outlier test: 5.0 -> 25.0
    outlier = study_hours.copy()
    outlier[-1] = 25.0
    s0, s1 = summary(study_hours), summary(outlier)
    print("\n--- Outlier test (5.0 -> 25.0) ---")
    print(f"{'metric':>16} {'original':>10} {'outlier':>10}")
    for k in ("mean", "median", "var_population", "var_sample"):
        print(f"{k:>16} {s0[k]:>10.4f} {s1[k]:>10.4f}")
    print(f"correlation with marks: {correlation(study_hours, quiz_marks):.4f} -> "
          f"{correlation(outlier, quiz_marks):.4f}")

    # 4. Constant vector test
    const = np.full(8, 5.0)
    print("\n--- Constant vector test ([5]*8) ---")
    show("constant summary", summary(const))
    c = correlation(const, quiz_marks)
    print("correlation with marks:", "undefined (std = 0, division by zero avoided)" if c is None else c)

    # 5. Gradient descent with two learning rates
    print("\n--- Gradient descent (MSE, y = w*x + b, 50 iterations) ---")
    plt.figure(figsize=(7, 4.5))
    for lr in (0.01, 0.1):
        w, b, losses = gradient_descent(study_hours, quiz_marks, lr)
        status = "diverged" if (not np.isfinite(losses[-1]) or losses[-1] > losses[0]) else "converging"
        print(f"lr={lr}: start loss={losses[0]:.2f}, final loss={losses[-1]:.4g}, "
              f"w={w:.4g}, b={b:.4g}  [{status}]")
        plt.plot(range(len(losses)), losses, marker="o", ms=3, label=f"lr={lr}")
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("MSE loss (log scale)")
    plt.title("Gradient descent: loss vs iteration")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "loss_plot.png"), dpi=150)
    print(f"\nSaved plot to {os.path.join('outputs', 'loss_plot.png')}")

    # Least-squares reference solution
    w_ls, b_ls = np.polyfit(study_hours, quiz_marks, 1)
    print(f"Closed-form least squares reference: w={w_ls:.4f}, b={b_ls:.4f}")


if __name__ == "__main__":
    main()
