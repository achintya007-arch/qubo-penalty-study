# QUBO penalty study: where quantum optimisation breaks

A small experiment on a question that decides whether QUBO-based optimisation works in practice: **how large should the penalty weight be?**

**Report (PDF, 2 pages):** [QUBO_Penalty_Study.pdf](QUBO_Penalty_Study.pdf)

![P(optimal) vs penalty weight](results/penalty_sweep.png)

## The problem

Assign *n* deliveries to *m* vehicles. Each pairing has a cost (distance from the vehicle's depot), and vehicle loads should stay balanced. Every delivery must go on exactly one vehicle.

A QUBO cannot hold that rule directly, so it becomes a penalty:
`λ · Σ_i (1 − Σ_v x_iv)²`. The study sweeps λ from 0.1× to 16× the largest assignment cost.

## Solvers

| Solver | Notes |
|---|---|
| Brute force | exact optimum, used to score the others |
| Simulated annealing | single-bit flips, geometric cooling, 200 runs per setting |
| Tabu search | best-move with aspiration, 200 runs per setting |
| QAOA with penalty | standard X mixer, p = 2, angles tuned with COBYLA |
| QAOA with the constraint in the circuit | one-hot initial state per delivery and ring-hopping (XY-type) mixer, p = 2, no penalty |

QAOA is simulated exactly with NumPy statevectors (10–12 qubits): ideal, noise-free numbers.

## Results (12 random instances per size, seed 7)

| | 5 deliveries × 2 vehicles | 4 deliveries × 3 vehicles |
|---|---|---|
| Penalty below ~0.5× | no solver returned a valid plan | same |
| Simulated annealing P(optimal), λ ×1 → ×16 | 0.41 → 0.04 | 0.33 → 0.015 |
| Tabu search P(optimal), λ ≥ ×1 | 0.64–0.68 | 0.69–0.72 |
| QAOA with penalty, P(optimal) at ×16 | 0.031 (97% valid) | 0.003 (21% valid) |
| QAOA, constraint in the circuit | 0.087 (always valid) | 0.097 (always valid) |
| Random valid plan | 0.031 | 0.012 |

**Why annealing fails at high penalty:** moving a delivery between vehicles takes two bit flips, and the plan in between is invalid and pays the full penalty. With a large λ that is a wall. With the starting temperature fixed at the cost scale instead of the penalty scale, the drop is the same (5×2: 0.45 → 0.03; 4×3: 0.37 → 0.01), so it is not a cooling-schedule artefact.

## Limits

- Tiny instances (10–12 binary variables): a classical computer solves them instantly. **No quantum advantage is claimed.**
- QAOA is simulated without noise.
- Tabu search was the most robust solver at every safe penalty weight.

## Run it

```bash
pip install -r requirements.txt
python study.py 5 2 12   # 5 deliveries, 2 vehicles, 12 instances (~3.5 min)
python study.py 4 3 12   # 4 deliveries, 3 vehicles, 12 instances (~4 min)
```

Results are written to `results/`.

Akella Ahlad Achintya · December 2026
