# Variational Inference in Bayesian Neural Networks


Bayesian neural networks differ from traditional neural networks in that their weights are assigned a probability distribution instead of a single value or point estimate. These probability distributions help describe the uncertainty in weights and can be used to estimate uncertainty in predictions. Training a Bayesian neural network via variational inference learns the parameters of these distributions instead of the weights directly.

## Probabilistic Model

A neural network can be viewed as a probabilistic model:
$$
p(y|x,w)
$$
For classification, \(y\) represents a set of classes and \(p(y|x,w)\) is a categorical distribution. For regression, \(y\) is a continuous variable and \(p(y|x,w)\) is a Gaussian distribution.

Given a training dataset \(D = \{x^{(i)}, y^{(i)}\}\), we construct the likelihood function:
$$
p(D|w) = \prod_i p(y^{(i)}|x^{(i)},w)
$$
Maximizing this likelihood function provides the Maximum Likelihood Estimate (MLE) of \(w\). The usual optimization objective during training is the negative log likelihood, which for a categorical distribution is the cross-entropy error function, and for a Gaussian distribution, it is proportional to the sum of squares error function. However, MLE can lead to severe overfitting.

Multiplying the likelihood with a prior distribution \(p(w)\), by Bayes' theorem, gives the posterior distribution:
$$
p(w|D) \propto p(D|w) p(w)
$$
Maximizing \(p(D|w)p(w)\) provides the Maximum A Posteriori (MAP) estimate of \(w\), which has a regularizing effect and can help prevent overfitting.

Both MLE and MAP provide point estimates of parameters. A full posterior distribution over parameters allows us to make predictions that take weight uncertainty into account. This is captured by the posterior predictive distribution:
$$
p(y|x,D) = \int p(y|x,w)p(w|D)dw
$$
where the parameters are marginalized out.

## Variational Inference

Analytical solutions for the posterior \(p(w|D)\) in neural networks are often intractable. Therefore, we approximate the true posterior with a variational distribution \(q(w|\theta)\) whose parameters we aim to estimate by minimizing the Kullback-Leibler divergence:
$$
F(D,\theta) = KL(q(w|\theta) \| p(w)) - \mathbb{E}_{q(w|\theta)}[\log p(D|w)]
$$
This optimization objective, known as the variational free energy, comprises:
- **Complexity Cost**: KL divergence between the variational distribution \(q(w|\theta)\) and the prior \(p(w)\).
- **Likelihood Cost**: Expected value of the log likelihood with respect to the variational distribution.

Approximating the cost function can be done by drawing samples:
$$
F(D,\theta) \approx \frac{1}{N} \sum_{i=1}^N [\log q(w^{(i)}|\theta) - \log p(w^{(i)}) - \log p(D|w^{(i)})]
$$

## Network Training

A training iteration involves a forward pass and a backward pass. During the forward pass, a sample is drawn from the variational posterior distribution to evaluate the approximate cost function. The first two terms of the cost function are data-independent and can be evaluated layer-wise, while the last term is data-dependent and evaluated at the end of the forward pass. During the backward pass, gradients of \(\mu\) and \(\sigma\) are calculated via backpropagation to update their values using an optimizer.

## Uncertainty Characterization

Uncertainty in predictions arising from the uncertainty in weights is termed epistemic uncertainty, which can be reduced with more data. Aleatoric uncertainty, which arises from inherent noise in the training data, cannot be reduced by more data.


## References

- Blundell, C., et al. "Weight Uncertainty in Neural Networks." ICML, 2015.
