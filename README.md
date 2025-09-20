# Efficient Semi-Supervised Inference with Black-Box ML

This repo implements a general semi-supervised (SS) inference framework [^xu2025] that uses **unlabeled labeled** and **black-box ML predictions** to improve efficiency. We target **general statistical parameters** (means, ATEs, regression coefficients, etc.) under **general semiparametric models**. We implement two types of estimators:
- **Efficient SS estimator** [`/source file`](./src/effSS.py)
- **Prediction-powered SS estimator** [`/source file`](./src/ppSS.py)

Both SS estimators are safe to use, i.e. they provide tighter confidence intervals compared to a supervised estimator while maintaining nominal coverage levels. Some additional highlights of our methods include:
- **Flexibility**: the efficient SS estimator allows the usage of flexible ML estimator to estimate the conditional efficient influence function via cross-fitting.
- **ML prediction-agnostic**: the prediction-powered SS estimator allows the incorporation of any black-box ML predictions regardless their quality.

---

## Example Notebooks

- Poisson generalized linear model: [`/notebooks`](./notebooks/GLM_poisson.ipynb)
- Mean estimation: [`/notebooks`](./notebooks/mean.ipynb)

---

## Citations

[^xu2025]: [Xu, Z., Witten, D. and Shojaie, A., 2025. A unified framework for semiparametrically efficient semi-supervised learning. arXiv preprint arXiv:2502.17741.](https://arxiv.org/abs/2502.17741)