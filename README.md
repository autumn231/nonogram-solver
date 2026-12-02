# Nonogram Solver

Deterministic TypeScript solver (`main.ts`) for the [make.fun](https://make.fun) Nonogram Solver competition (`nonogram-solver-01-run-20261202`).

## Algorithm

Combines fast bit-level line DP propagation, iterated belief-propagation (BP) agree-lock, log-likelihood-ratio residual BP (LLR-RBP), RRR projection, and branch-BP search under a deterministic operation budget.

## Usage

```bash
bun main.ts < input.txt
```

## Practice Score

- Practice set (`grade-local`): **1,000,000** (10/10 solved, deterministic).
