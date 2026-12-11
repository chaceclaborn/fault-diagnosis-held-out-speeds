"""Decision tree (CART) and random forest from scratch.

Split rule: at each node try every feature (or a random subset of max_features of
them) and every threshold halfway between consecutive distinct values. Keep the cut
whose two children have the lowest weighted Gini impurity:
    Gini(S) = 1 − Σ_c p_c²                  p_c = share of class c in S
    cost    = (n_L·Gini(L) + n_R·Gini(R)) / n
Stop at max_depth, at a pure node, or when no cut lowers the impurity. A leaf stores
its class shares; predict = the largest share.

Random forest: grow B trees, each on a bootstrap resample of the rows, with only
sqrt(d) random candidate features per split, then average the trees' leaf shares.
The randomness decorrelates the trees, so averaging cancels their individual errors.

Shapes: X (n, d), y (n,) ints 0..K-1, proba (m, K).
A tree is a list of nodes [feature, threshold, left, right, value]; feature −1 = leaf.
"""

import numpy as np


def _best_split(X, Y1h, feats, min_leaf):
    n = len(X)
    tot = Y1h.sum(0)                                         # (K,)
    nl = np.arange(1, n)                                     # (n-1,) rows left of each cut
    nr = n - nl
    best = (np.inf, None, None)
    for j in feats:
        order = np.argsort(X[:, j], kind="stable")
        xs = X[order, j]                                     # (n,)
        left = np.cumsum(Y1h[order], 0)[:-1]                 # (n-1, K) class counts left of each cut
        right = tot - left                                   # (n-1, K)
        gl = 1 - ((left / nl[:, None]) ** 2).sum(1)          # (n-1,)
        gr = 1 - ((right / nr[:, None]) ** 2).sum(1)         # (n-1,)
        cost = (nl * gl + nr * gr) / n                       # (n-1,)
        ok = (xs[1:] > xs[:-1]) & (nl >= min_leaf) & (nr >= min_leaf)
        if not ok.any():
            continue
        cost = np.where(ok, cost, np.inf)
        i = int(np.argmin(cost))
        if cost[i] < best[0]:
            best = (cost[i], j, 0.5 * (xs[i] + xs[i + 1]))
    return best


def fit(X, y, max_depth=None, min_leaf=1, max_features=None, rng=None, n_classes=None):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    K = n_classes or int(y.max()) + 1
    Y1h = np.eye(K)[y]                                       # (n, K)
    d = X.shape[1]
    nodes = []

    def grow(idx, depth):
        value = Y1h[idx].mean(0)                             # (K,)
        me = len(nodes)
        nodes.append([-1, 0.0, -1, -1, value])
        if value.max() == 1.0 or len(idx) < 2 * min_leaf or (max_depth is not None and depth >= max_depth):
            return me
        feats = np.arange(d) if max_features is None else rng.choice(d, max_features, replace=False)
        cost, j, t = _best_split(X[idx], Y1h[idx], feats, min_leaf)
        if j is None or cost >= 1 - (value ** 2).sum() - 1e-12:
            return me
        go_left = X[idx, j] <= t
        left = grow(idx[go_left], depth + 1)
        right = grow(idx[~go_left], depth + 1)
        nodes[me][:4] = [j, t, left, right]
        return me

    grow(np.arange(len(y)), 0)
    return nodes


def predict_proba(nodes, X):
    X = np.asarray(X, dtype=float)
    out = np.empty((len(X), len(nodes[0][4])))               # (m, K)

    def walk(node, idx):
        f, t, l, r, v = nodes[node]
        if f < 0:
            out[idx] = v
            return
        m = X[idx, f] <= t
        walk(l, idx[m])
        walk(r, idx[~m])

    walk(0, np.arange(len(X)))
    return out


def predict(nodes, X):
    return predict_proba(nodes, X).argmax(1)


def forest_fit(X, y, n_trees=100, max_features="sqrt", max_depth=None, min_leaf=1, seed=6630):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    rng = np.random.default_rng(seed)
    n, d = X.shape
    m = max(1, int(np.sqrt(d))) if max_features == "sqrt" else max_features
    K = int(y.max()) + 1
    trees = []
    for _ in range(n_trees):
        b = rng.integers(0, n, n)                            # bootstrap rows, (n,)
        trees.append(fit(X[b], y[b], max_depth, min_leaf, m, rng, K))
    return trees


def forest_proba(trees, X):
    return np.mean([predict_proba(t, X) for t in trees], 0)  # (m, K)


def forest_predict(trees, X):
    return forest_proba(trees, X).argmax(1)
