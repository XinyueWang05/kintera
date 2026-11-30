import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
for k in a.files:
    x, y = a[k], b[k]
    if x.dtype == bool: print(f"{k:14s} {'bitwise' if np.array_equal(x, y) else 'DIFF'} (flags; true count {int(x.sum())} vs {int(y.sum())})"); continue
    if np.array_equal(x, y): print(f"{k:14s} bitwise"); continue
    d = np.abs(x - y); m = np.abs(x) > 0
    print(f"{k:14s} max abs {d.max():.3e} max rel {(d[m]/np.abs(x[m])).max():.3e}")
