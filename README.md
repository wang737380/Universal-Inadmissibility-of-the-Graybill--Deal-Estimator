# Graybill–Deal Inadmissibility and Common-Mean Estimation

This repository accompanies Jiayi Wang’s preprint *Universal Inadmissibility of the Graybill–Deal Estimator, Admissibility Classification of Variance-Ratio Rules, and Finite-Sample Efficiency Bounds in Common-Mean Estimation*.

- [Read the paper (PDF)](graybill_deal_reorganized.pdf)
- [View the supplementary material and reproduction instructions](supplementary/README.md)

## About the paper

The paper studies the estimation of a common mean from independent normal samples with unknown, possibly unequal variances. It gives a constructive proof that the Graybill–Deal estimator is inadmissible under squared-error loss for any finite number of groups, with at least two observations per group.

For two groups, the paper characterizes which rules whose weights depend only on the sample variance ratio remain admissible when competing rules may also use the standardized squared difference between the sample means. It also gives finite-sample bounds on how much a globally dominating rule can improve mean squared error (MSE).

## Reproduce a certified result

The supplementary material includes coefficient tables, directed-rounding certificates, Python verification scripts, and reported risk values. for sample sizes $(n_1,n_2)=(3,7)$, the same rule strictly improves on Graybill–Deal across the full parameter space. It reduces MSE by more than **10.27%** throughout $\rho\in[0.98,0.999]$. At $\rho=0.999$, it reduces MSE by **42.08%** and removes **84.89%** of Graybill–Deal’s excess MSE over the known-variance oracle.

Here $\rho$ is the first sample mean’s variance divided by the sum of the two sample-mean variances. The supplementary material includes the coefficient tables, directed-rounding certificates, Python verification scripts, and reported risk values.

To verify the uniform bound and reproduce the pointwise result, run the following from the repository root with Python 3.10 or later.

```sh
python -m pip install numpy
cd supplementary
python gains.py rule_1_3_broad.json --order 30 --uniform-gain 0.98 0.999 10.27
python gains.py rule_1_3_broad.json --order 30 --extra 0.999 --output risk_3_7.csv
```

See the [supplementary README](supplementary/README.md) for the global domination certificates and finite-prior dual bounds.
