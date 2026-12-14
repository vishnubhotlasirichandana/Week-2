"""
Week 02 - Mathematics & Statistics for ML: Study-time Statistics
Data: self-created synthetic sample (8 paired observations).
Variance convention: population (ddof=0, divide by n) and sample
(ddof=1, divide by n-1) are both reported and labelled.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # works without a display
import matplotlib.pyplot as plt

os.makedirs("outputs", exist_ok=True)

# ---------------- Data ----------------
study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks  = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)


def describe(x, label):
    print(f"\n--- {label} ---")
    print("values          :", x)
    print("mean            :", round(float(np.mean(x)), 4))
    print("median          :", round(float(np.median(x)), 4))
    print("pop. variance   :", round(float(np.var(x, ddof=0)), 4), "(divide by n)")
    print("sample variance :", round(float(np.var(x, ddof=1)), 4), "(divide by n-1)")
    print("pop. std dev    :", round(float(np.std(x, ddof=0)), 4))
    print("sample std dev  :", round(float(np.std(x, ddof=1)), 4))


def safe_corr(x, y):
    """Pearson correlation; returns None if either std dev is 0."""
    sx, sy = np.std(x), np.std(y)
    if sx == 0 or sy == 0:
        return None
    cov = np.mean((x - x.mean()) * (y - y.mean()))
    return cov / (sx * sy)


def fmt(v):
    return "undefined (std dev = 0, division by zero avoided)" if v is None else round(float(v), 4)


# ---------------- 1. Basic statistics ----------------
describe(study_hours, "Study hours")

# ---------------- 2. Dot product, covariance, correlation ----------------
a, b = np.array([1, 2, 3]), np.array([4, 5, 6])
print("\nDot product a.b (small vectors)    =", np.dot(a, b))
print("Dot product study_hours.quiz_marks =", np.dot(study_hours, quiz_marks))

print("Covariance (population, ddof=0)    =", round(float(np.cov(study_hours, quiz_marks, ddof=0)[0, 1]), 4))
print("Covariance (sample, ddof=1)        =", round(float(np.cov(study_hours, quiz_marks, ddof=1)[0, 1]), 4))
print("Correlation (hours vs marks)       =", fmt(safe_corr(study_hours, quiz_marks)))
print("Note: correlation does not prove that studying causes higher marks.")

# ---------------- 3. Outlier test ----------------
outlier = study_hours.copy()
outlier[-1] = 25.0
describe(outlier, "Outlier test (5.0 -> 25.0)")
print("Correlation with outlier           =", fmt(safe_corr(outlier, quiz_marks)))

# ---------------- 4. Constant vector test ----------------
const = np.full(8, 5.0)
describe(const, "Constant vector [5]*8")
print("Correlation with constant vector   =", fmt(safe_corr(const, quiz_marks)))


# ---------------- 5. Gradient descent ----------------
def gradient_descent(x, y, lr, iters=50):
    """Fit y = w*x + b by minimising MSE."""
    w, b, losses = 0.0, 0.0, []
    for i in range(iters):
        pred = w * x + b
        loss = np.mean((pred - y) ** 2)
        if not np.isfinite(loss) or loss > 1e12:
            print(f"  lr={lr}: DIVERGED at iteration {i}, stopped early")
            break
        losses.append(loss)
        dw = 2 * np.mean((pred - y) * x)
        db = 2 * np.mean(pred - y)
        w -= lr * dw
        b -= lr * db
    return losses, w, b


print("\n--- Gradient descent (MSE, 50 iterations) ---")
plt.figure(figsize=(7, 4))
for lr in (0.01, 0.1):
    losses, w, b = gradient_descent(study_hours, quiz_marks, lr)
    print(f"lr={lr}: iterations run={len(losses)}, first loss={losses[0]:.2f}, "
          f"last loss={losses[-1]:.4g}, w={w:.4g}, b={b:.4g}")
    plt.plot(losses, label=f"lr = {lr}")
plt.yscale("log")
plt.xlabel("Iteration")
plt.ylabel("MSE loss (log scale)")
plt.title("Loss vs iteration")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/loss_plot.png", dpi=150)
print("Saved outputs/loss_plot.png")
