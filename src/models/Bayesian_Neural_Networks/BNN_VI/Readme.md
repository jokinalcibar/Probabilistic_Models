# Variational Inference in Bayesian Neural Networks

This repository demonstrates the implementation and training of a Bayesian neural network using Keras, based on the approach outlined in "Weight Uncertainty in Neural Networks (Bayes by Backprop)." The examples utilize Keras 2.2.4 and TensorFlow 1.12.0, but for more sophisticated Bayesian methods, TensorFlow Probability is recommended.

## Overview

Bayesian Neural Networks (BNNs) differ from traditional neural networks by treating weights as probability distributions rather than fixed values. This allows the network to express uncertainty in its predictions.

### Probabilistic Model

A neural network is treated as a probabilistic model:

$$
p(y | x, w)
$$

Depending on the task:
- **Classification**: $y$ is categorical, $p(y | x, w)$ follows a categorical distribution.
- **Regression**: $y$ is continuous, $p(y | x, w)$ follows a Gaussian distribution.

Given a dataset $D = \{(x^{(i)}, y^{(i)})\}$, the likelihood function is:

$$
p(D | w) = \prod_{i} p(y^{(i)} | x^{(i)}, w)
$$

Maximizing this likelihood provides the Maximum Likelihood Estimate (MLE) of $w$. Incorporating a prior distribution $p(w)$ modifies this to:

$$
p(w | D) \propto p(D | w) p(w)
$$

### Variational Inference

The posterior $p(w | D)$ is often intractable, requiring approximation through a variational distribution $q(w | \theta)$:

$$
\begin{align*}
\mathcal{F}(D, \theta) = \text{KL}(q(w | \theta) \,||\, p(w)) - \mathbb{E}_{q(w | \theta)}[\log p(D | w)]
\end{align*}
$$

This cost function, the variational free energy, consists of:
- **Complexity Cost**: KL-divergence between $q(w | \theta)$ and $p(w)$.
- **Likelihood Cost**: Expected log-likelihood under the variational distribution.

Approximating the cost function:

$$
\begin{align*}
\mathcal{F}(D, \theta) \approx \frac{1}{N} \sum_{i=1}^N [\log q(w^{(i)} | \theta) - \log p(w^{(i)}) - \log p(D | w^{(i)})]
\end{align*}
$$

## Network Training

- **Forward Pass**: Sample from $q(w | \theta)$ and compute the approximate cost.
- **Backward Pass**: Update parameters $\mu$ and $\sigma$ through backpropagation.

### Re-parameterization Trick

To enable gradient-based optimization:

$$
t(\mu, \sigma, \epsilon) = \mu + \sigma \odot \epsilon
$$

where $\epsilon \sim \mathcal{N}(0, I)$.

## Uncertainty Characterization

- **Epistemic Uncertainty**: Reduces with more data.
- **Aleatoric Uncertainty**: Inherent data noise, irreducible.


## References

- Blundell, C., et al. "Weight Uncertainty in Neural Networks." ICML, 2015.
