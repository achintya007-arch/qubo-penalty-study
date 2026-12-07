"""QUBO penalty study: delivery-to-vehicle assignment.

Problem: n deliveries, m vehicles. x[i,v] = 1 if delivery i goes on vehicle v.
  cost  = sum_iv c[i,v] x[i,v]                    (distance / cost of that assignment)
        + B * sum_v (load_v - target)^2            (keep vehicle loads balanced)
  hard  : every delivery on exactly one vehicle   (one-hot per delivery)
The hard constraint becomes a penalty  lam * sum_i (1 - sum_v x[i,v])^2  in the QUBO.

Question: how does the penalty weight lam decide whether each solver returns valid
answers, and how good they are? Solvers: exact brute force, simulated annealing,
tabu search, QAOA with the penalty (X mixer), and QAOA with the constraint built into
the circuit (one-hot initial state + XY-type mixer, so lam is not needed at all).

QAOA is simulated exactly with NumPy statevectors (10-12 qubits), so the numbers are
ideal, noise-free results.
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
from scipy.optimize import minimize

RNG_SEED = 7


# ----------------------------------------------------------------------------- problem
def make_instance(n, m, rng):
    """Random instance: costs c[i,v], weights w[i], load-balance weight B."""
    depots = rng.uniform(0, 10, size=(m, 2))
    stops = rng.uniform(0, 10, size=(n, 2))
    c = np.linalg.norm(stops[:, None, :] - depots[None, :, :], axis=2)  # n x m
    w = rng.integers(1, 4, size=n).astype(float)
    B = 0.5
    return {"n": n, "m": m, "c": c, "w": w, "B": B, "target": w.sum() / m}


def objective(inst, x):
    """True objective of a binary assignment x (n x m), ignoring feasibility."""
    load = (inst["w"][:, None] * x).sum(axis=0)
    return float((inst["c"] * x).sum() + inst["B"] * ((load - inst["target"]) ** 2).sum())


def feasible(x):
    return bool(np.all(x.sum(axis=1) == 1))


def qubo_matrix(inst, lam):
    """Upper-triangular QUBO Q with E(x) = x^T Q x + const, variables k = i*m + v."""
    n, m, c, w, B, t = inst["n"], inst["m"], inst["c"], inst["w"], inst["B"], inst["target"]
    N = n * m
    Q = np.zeros((N, N))
    const = 0.0
    k = lambda i, v: i * m + v
    for i in range(n):
        for v in range(m):
            Q[k(i, v), k(i, v)] += c[i, v]
    # load balance: B * (sum_i w_i x_iv - t)^2
    for v in range(m):
        const += B * t * t
        for i in range(n):
            Q[k(i, v), k(i, v)] += B * (w[i] ** 2 - 2 * t * w[i])
            for j in range(i + 1, n):
                Q[k(i, v), k(j, v)] += 2 * B * w[i] * w[j]
    # one-hot penalty: lam * (1 - sum_v x_iv)^2
    for i in range(n):
        const += lam
        for v in range(m):
            Q[k(i, v), k(i, v)] += -lam
            for u in range(v + 1, m):
                Q[k(i, v), k(i, u)] += 2 * lam
    return Q, const


def energies_all(Q, const, N):
    """Energy of every bitstring (index b -> bits little-endian: bit k = (b >> k) & 1)."""
    b = np.arange(2**N)
    X = ((b[:, None] >> np.arange(N)) & 1).astype(float)
    return np.einsum("bi,ij,bj->b", X, Q, X) + const, X


# ----------------------------------------------------------------------------- exact
def brute_force(inst):
    n, m = inst["n"], inst["m"]
    best, best_x = np.inf, None
    for a in itertools.product(range(m), repeat=n):
        x = np.zeros((n, m))
        x[np.arange(n), a] = 1
        f = objective(inst, x)
        if f < best:
            best, best_x = f, x
    return best, best_x


# ----------------------------------------------------------------------------- heuristics
def simulated_annealing(Q, const, N, rng, sweeps=200, t0=None, t1=0.01):
    Qs = Q + Q.T  # symmetric off-diagonal x2; diagonal doubled
    diag = np.diag(Q)
    x = rng.integers(0, 2, N).astype(float)
    if t0 is None:
        t0 = max(1e-3, np.abs(Q).max())
    temps = np.geomspace(t0, t1, sweeps)
    for T in temps:
        for k in rng.permutation(N):
            # energy change of flipping bit k
            s = Qs[k] @ x - Qs[k, k] * x[k]
            d = (1 - 2 * x[k]) * (diag[k] + s)
            if d <= 0 or rng.random() < np.exp(-d / T):
                x[k] = 1 - x[k]
    return x


def tabu_search(Q, const, N, rng, iters=150, tenure=None):
    Qs = Q + Q.T
    diag = np.diag(Q)
    tenure = tenure or max(2, N // 4)
    x = rng.integers(0, 2, N).astype(float)
    e = x @ Q @ x
    best_x, best_e = x.copy(), e
    tabu = np.zeros(N, dtype=int)
    for it in range(iters):
        s = Qs @ x - np.diag(Qs) * x
        deltas = (1 - 2 * x) * (diag + s)
        cand = np.where((tabu <= it) | (e + deltas < best_e))[0]  # aspiration
        k = cand[np.argmin(deltas[cand])]
        x[k] = 1 - x[k]
        e += deltas[k]
        tabu[k] = it + tenure
        if e < best_e - 1e-12:
            best_e, best_x = e, x.copy()
    return best_x


# ----------------------------------------------------------------------------- QAOA (penalty, X mixer)
def qaoa_penalty_probs(E, N, p, rng, restarts=4):
    """Standard QAOA on the full 2^N space. E = energies of all bitstrings."""
    En = E / np.abs(E).max()  # scale so angle ranges are comparable across lam
    dim = 2**N

    def state(params):
        g, b = params[:p], params[p:]
        psi = np.full(dim, 1 / np.sqrt(dim), dtype=complex)
        for layer in range(p):
            psi *= np.exp(-1j * g[layer] * En)
            # X mixer: exp(-i b X) on every qubit
            cb, sb = np.cos(b[layer]), -1j * np.sin(b[layer])
            psi = psi.reshape([2] * N)
            for q in range(N):
                a0 = np.take(psi, 0, axis=N - 1 - q)
                a1 = np.take(psi, 1, axis=N - 1 - q)
                psi = np.stack([cb * a0 + sb * a1, sb * a0 + cb * a1], axis=N - 1 - q)
            psi = psi.reshape(dim)
        return psi

    def f(params):
        pr = np.abs(state(params)) ** 2
        return float(pr @ En)

    best = None
    for _ in range(restarts):
        x0 = np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)])
        r = minimize(f, x0, method="COBYLA", options={"maxiter": 300})
        if best is None or r.fun < best.fun:
            best = r
    return np.abs(state(best.x)) ** 2


# ----------------------------------------------------------------------------- QAOA (constraint built in)
def qaoa_onehot_probs(inst, p, rng, restarts=4):
    """QAOA in the feasible subspace only: each delivery is one of m states.

    Initial state: uniform over valid assignments (one-hot W-state per delivery).
    Mixer: XY-ring hopping between vehicles within each delivery, so no state ever
    leaves the valid subspace. No penalty term, so lam does not exist here.
    Returns probabilities over the m^n valid assignments and their objective values.
    """
    n, m = inst["n"], inst["m"]
    assigns = list(itertools.product(range(m), repeat=n))
    F = np.empty(len(assigns))
    for idx, a in enumerate(assigns):
        x = np.zeros((n, m))
        x[np.arange(n), a] = 1
        F[idx] = objective(inst, x)
    Fn = F / np.abs(F).max()
    # ring hopping matrix on one delivery (m states); for m = 2 this is Pauli X
    H = np.zeros((m, m))
    for v in range(m):
        H[v, (v + 1) % m] = H[(v + 1) % m, v] = 1
    evals, evecs = np.linalg.eigh(H)

    def mixer(b):
        return (evecs * np.exp(-1j * b * evals)) @ evecs.conj().T

    dimv = m**n

    def state(params):
        g, b = params[:p], params[p:]
        psi = np.full(dimv, 1 / np.sqrt(dimv), dtype=complex)
        for layer in range(p):
            psi *= np.exp(-1j * g[layer] * Fn)
            U = mixer(b[layer])
            psi = psi.reshape([m] * n)
            for i in range(n):
                psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [i])), 0, i)
            psi = psi.reshape(dimv)
        return psi

    def f(params):
        pr = np.abs(state(params)) ** 2
        return float(pr @ Fn)

    best = None
    for _ in range(restarts):
        x0 = np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)])
        r = minimize(f, x0, method="COBYLA", options={"maxiter": 300})
        if best is None or r.fun < best.fun:
            best = r
    return np.abs(state(best.x)) ** 2, F


# ----------------------------------------------------------------------------- evaluation
def evaluate(inst, lam_mults, p=2, runs=200, rng=None):
    n, m = inst["n"], inst["m"]
    N = n * m
    opt, _ = brute_force(inst)
    scale = float(np.abs(inst["c"]).max())  # natural cost scale for the penalty
    out = {"opt": opt, "random_feasible_p": (m**n) / 2**N}
    rows = []
    for mult in lam_mults:
        lam = mult * scale
        Q, const = qubo_matrix(inst, lam)
        E, X = energies_all(Q, const, N)

        def score(xflat):
            x = xflat.reshape(n, m)
            ok = feasible(x)
            return ok, ok and abs(objective(inst, x) - opt) < 1e-9

        res = {"lam_mult": mult}
        for name, fn in [("SA", simulated_annealing), ("Tabu", tabu_search)]:
            t = time.perf_counter()
            feas = optc = 0
            for _ in range(runs):
                ok, isopt = score(fn(Q, const, N, rng))
                feas += ok
                optc += isopt
            res[name] = {"p_feasible": feas / runs, "p_optimal": optc / runs,
                         "time_s": time.perf_counter() - t}
        t = time.perf_counter()
        pr = qaoa_penalty_probs(E, N, p, rng)
        fe = X.reshape(-1, n, m).sum(axis=2)
        fmask = np.all(fe == 1, axis=1)
        objs = np.array([objective(inst, X[b].reshape(n, m)) for b in range(2**N)])
        omask = fmask & (np.abs(objs - opt) < 1e-9)
        res["QAOA-penalty"] = {"p_feasible": float(pr[fmask].sum()),
                               "p_optimal": float(pr[omask].sum()),
                               "time_s": time.perf_counter() - t}
        rows.append(res)
    t = time.perf_counter()
    pr, F = qaoa_onehot_probs(inst, p, rng)
    out["QAOA-onehot"] = {"p_feasible": 1.0,
                          "p_optimal": float(pr[np.abs(F - opt) < 1e-9].sum()),
                          "time_s": time.perf_counter() - t,
                          "random_p_optimal": float((np.abs(F - opt) < 1e-9).mean())}
    out["rows"] = rows
    return out


if __name__ == "__main__":
    import sys
    n, m, k = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(RNG_SEED + 100 * n + m)
    lam_mults = [0.1, 0.25, 0.5, 1, 2, 4, 8, 16]
    results = []
    for idx in range(k):
        inst = make_instance(n, m, rng)
        r = evaluate(inst, lam_mults, rng=rng)
        r["instance"] = idx
        results.append(r)
        print(f"n={n} m={m} instance {idx} done", flush=True)
    json.dump({"n": n, "m": m, "instances": k, "lam_mults": lam_mults, "p": 2,
               "seed": RNG_SEED, "results": results},
              open(f"results/results_n{n}_m{m}.json", "w"), indent=1)
