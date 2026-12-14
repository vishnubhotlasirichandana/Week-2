"""
Sheet 3 walkthrough reproduction.
REPLACE the code below with the exact sample code and inputs from your
Sheet 3 (Hands-On Code Walkthrough), run it unchanged, and save its output.
The placeholder below is a minimal stand-in using the same concepts.
"""
import numpy as np

x = np.array([2.0, 4.0, 6.0, 8.0])
print("mean   :", x.mean())
print("median :", np.median(x))
print("var (population):", x.var())
print("var (sample)    :", x.var(ddof=1))
print("dot([1,2,3],[4,5,6]) =", np.dot([1, 2, 3], [4, 5, 6]))
