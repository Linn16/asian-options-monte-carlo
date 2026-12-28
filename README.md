# Monte Carlo and quasi-Monte Carlo pricing of Asian options

Pricing a discretely monitored arithmetic Asian call under Black–Scholes with plain Monte Carlo, variance reduction (antithetic variables, a geometric Asian control variate) and randomized quasi-Monte Carlo (scrambled Sobol sequences, with the standard and the Brownian bridge path constructions). Methods are compared by efficiency: variance × CPU time.

Personal project, M2 (December 2026).

## Problem

Arithmetic Asian call with S₀ = K = 100, r = 0.05, σ = 0.2, T = 1 and n = 52 weekly monitoring dates (S₀ excluded from the average). Paths are simulated exactly at the monitoring dates, so the only error is statistical. Every estimator is validated against closed forms: the Black–Scholes call and the geometric Asian call (5.6374).

## Key results

Arithmetic Asian call, price ≈ 5.855. Monte Carlo rows use M = 10⁵ paths; randomized QMC rows use M = 2¹⁶ points and R = 20 independent scramblings. `std_error` is the error of one estimate, and `cpu_time` its cost.

| Method | Price | Std error | VRF | Efficiency |
| --- | --- | --- | --- | --- |
| Plain MC | 5.8669 | 0.02571 | 1 | 1 |
| Antithetic | 5.8568 | 0.01782 | 2.1 | 2.8 |
| Control variate (geometric Asian) | 5.8545 | 0.00071 | 1328 | 1107 |
| Antithetic + control variate | 5.8552 | 0.00075 | 1180 | 1286 |
| Sobol | 5.8559 | 0.00501 | 40 | 15 |
| Sobol + Brownian bridge | 5.8537 | 0.00061 | 2692 | 627 |

VRF = variance of plain MC / variance of the method, at equal number of points. Efficiency = 1 / (std error² × CPU time), normalized to plain MC. CPU times, and so the efficiency column, depend on the machine.

![Plain MC vs randomized QMC](figures/rqmc_convergence.png)

- **Control variate.** The arithmetic and geometric payoffs are almost perfectly correlated (ρ ≈ 0.9996, b* ≈ 1.03), so the variance drops by a factor of about 1300.
- **Antithetic variables** give a VRF of about 2 (ρ ≈ −0.52 within pairs), but add nothing on top of the control variate: the residual A − b*G is essentially an even function of the Gaussian inputs, and antithetic pairs only cancel the odd part.
- **Randomized QMC.** With the standard construction, the error decreases like M^−0.55, barely faster than Monte Carlo. With the Brownian bridge, W_T is driven by the first Sobol coordinate, W_{T/2} by the second, and so on: the coordinates that carry most of the variance of the average are the ones where Sobol points are best distributed. The rate improves to M^−0.77, and the variance at M = 2¹⁶ is about 2700 times smaller than plain MC.

![Arithmetic Asian price against the number of monitoring dates](figures/asian_price_vs_n.png)

## Repository structure

```
mcpricing/
  closed_forms.py   Black–Scholes call, geometric Asian call
  paths.py          exact GBM paths, antithetic pairs, Brownian bridge construction
  payoffs.py        European, arithmetic and geometric Asian calls
  pricers.py        plain MC, antithetic, control variate, randomized QMC
tests/
  test_pricing.py   MC vs closed forms within 3 standard errors, bridge covariance
results.ipynb       figures, summary table and conclusion
figures/            figures used in this README
```

## How to run

```bash
pip install -r requirements.txt
pytest                      # 5 tests, a few seconds
jupyter notebook results.ipynb
```

The notebook runs in under a minute.
