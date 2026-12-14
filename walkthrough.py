"""Reproduction of the Sheet 3 (Hands-On Code Walkthrough) baseline.

Uses the supplied sample inputs unchanged (no outlier, no constant vector):
descriptive statistics, dot product, correlation and one gradient descent run.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

print("mean   :", study_hours.mean())
print("median :", np.median(study_hours))
print("var (population, ddof=0):", study_hours.var())
print("var (sample, ddof=1)    :", study_hours.var(ddof=1))
print("std (population)        :", study_hours.std())
print("dot product             :", study_hours @ quiz_marks)
print("correlation             :", round(np.corrcoef(study_hours, quiz_marks)[0, 1], 4))

# Gradient descent, y = w*x + b, learning rate 0.01
w = b = 0.0
lr, losses = 0.01, []
for _ in range(50):
    err = w * study_hours + b - quiz_marks
    losses.append(np.mean(err ** 2))
    w -= lr * 2 * np.mean(err * study_hours)
    b -= lr * 2 * np.mean(err)
print(f"gradient descent lr={lr}: final loss={losses[-1]:.2f}, w={w:.3f}, b={b:.3f}")

plt.plot(losses)
plt.xlabel("Iteration"); plt.ylabel("MSE loss"); plt.title("Walkthrough: lr=0.01")
plt.savefig(os.path.join(OUT, "walkthrough_loss.png"), dpi=120)
