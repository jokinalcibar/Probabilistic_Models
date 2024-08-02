
# Variational Inference in Bayesian Neural Networks

Bayesian neural networks differ from plain neural networks in that their weights are assigned a probability distribution instead of a single value or point estimate. These probability distributions describe the uncertainty in weights and can be used to estimate uncertainty in predictions. Training a Bayesian neural network via variational inference learns the parameters of these distributions instead of the weights directly.

## Probabilistic Model

A neural network can be viewed as a probabilistic model $p(y|x,w)$. For classification, $y$ is a set of classes and $p(y|x,w)$ is a categorical distribution. For regression, $y$ is a continuous variable and $p(y|x,w)$ is a Gaussian distribution.

Given a training dataset $D = \{x^{(i)}, y^{(i)}\}$, we can construct the likelihood function $p(D|w) = \prod_i p(y^{(i)}|x^{(i)},w)$ which is a function of parameters $w$. Maximizing the likelihood function gives the maximum likelihood estimate (MLE) of $w$. The usual optimization objective during training is the negative log likelihood. For a categorical distribution this is the cross-entropy error function, for a Gaussian distribution this is proportional to the sum of squares error function. MLE can lead to severe overfitting though.

Multiplying the likelihood with a prior distribution $p(w)$ is, by Bayes' theorem, proportional to the posterior distribution $p(w|D) \propto p(D|w)p(w)$. Maximizing $p(D|w)p(w)$ gives the maximum a posteriori (MAP) estimate of $w$. Computing the MAP estimate has a regularizing effect and can prevent overfitting. The optimization objectives here are the same as for MLE plus a regularization term coming from the log prior.

Both MLE and MAP give point estimates of parameters. If we instead had a full posterior distribution over parameters, we could make predictions that take weight uncertainty into account. This is covered by the posterior predictive distribution $p(y|x,D) = \int p(y|x,w)p(w|D)dw$ in which the parameters have been marginalized out. This is equivalent to averaging predictions from an ensemble of neural networks weighted by the posterior probabilities of their parameters $w$.

## Variational Inference

Unfortunately, an analytical solution for the posterior $p(w|D)$ in neural networks is untractable. We therefore have to approximate the true posterior with a variational distribution $q(w|\theta)$ of known functional form whose parameters we want to estimate. This can be done by minimizing the Kullback-Leibler divergence between $q(w|\theta)$ and the true posterior $p(w|D)$.

The corresponding optimization objective or cost function is:
$$
\begin{align*}
F(D,\theta) = KL(q(w|\theta) \parallel p(w)) - \mathbb{E}_{q(w|\theta)}[\log p(D|w)]
\end{align*}
$$


This is known as the *variational free energy*. The first term is the Kullback-Leibler divergence between the variational distribution $q(w|\theta)$ and the prior $p(w)$ and is called the complexity cost. The second term is the expected value of the likelihood w.r.t. the variational distribution and is called the likelihood cost. By re-arranging the KL term, the cost function can also be written as:
$$
F(D,\theta) = \mathbb{E}_{q(w|\theta)}[\log q(w|\theta) - \log p(w) - \log p(D|w)]
$$


We see that all three terms in the equation are expectations w.r.t. the variational distribution $q(w|\theta)$. The cost function can therefore be approximated by drawing samples $w^{(i)}$ from $q(w|\theta)$.
$$
F(D,\theta) \approx \frac{1}{N} \sum_{i=1}^N [\log q(w^{(i)}|\theta) - \log p(w^{(i)}) - \log p(D|w^{(i)})] 
$$


In the following example, we'll use a Gaussian distribution for the variational posterior, parameterized by $\theta = (\mu, \sigma)$ where $\mu$ is the mean vector of the distribution and $\sigma$ the standard deviation vector. The elements of $\sigma$ are the elements of a diagonal covariance matrix which means that weights are assumed to be uncorrelated. Instead of parameterizing the neural network with weights $w$ directly we parameterize it with $\mu$ and $\sigma$ and therefore double the number of parameters compared to a plain neural network.

## Network Training

A training iteration consists of a forward-pass and a backward-pass. During a forward pass, a single sample is drawn from the variational posterior distribution. It is used to evaluate the approximate cost function defined by equation. The first two terms of the cost function are data-independent and can be evaluated layer-wise, the last term is data-dependent and is evaluated at the end of the forward pass. During a backward pass, gradients of $\mu$ and $\sigma$ are calculated via backpropagation so that their values can be updated by an optimizer.

Since a forward pass involves a stochastic sampling step, we have to apply the so-called re-parameterization trick for backpropagation to work. The trick is to sample from a parameter-free distribution and then transform the sampled $\epsilon$ with a deterministic function $t(\mu, \sigma, \epsilon)$ for which a gradient can be defined. Here, $\epsilon$ is drawn from a standard normal distribution i.e., $\epsilon \sim N(0, I)$ and function $t(\mu, \sigma, \epsilon) = \mu + \sigma \odot \epsilon$ shifts the sample by mean $\mu$ and scales it with $\sigma$ where $\odot$ is element-wise multiplication.

For numeric stability, we will parameterize the network with $\rho$ instead of $\sigma$ directly and transform $\rho$ with the softplus function to obtain $\sigma = \log(1 + \exp(\rho))$. This ensures that $\sigma$ is always positive. As a prior, a scale mixture of two Gaussians is used $p(w) = \pi N(w|0, \sigma_1^2) + (1 - \pi) N(w|0, \sigma_2^2)$ where $\sigma_1, \sigma_2$ and $\pi$ are hyper-parameters i.e., they are not learned during training.

## Uncertainty Characterization

Uncertainty in predictions that arise from the uncertainty in weights is called epistemic uncertainty. This kind of uncertainty can be reduced if we get more data. Consequently, epistemic uncertainty is higher in regions of no or little training data and lower in regions of more training data. Epistemic uncertainty is covered by the variational posterior distribution. Uncertainty coming from the inherent noise in training data is an example of aleatoric uncertainty. It cannot be reduced if we get more data. Aleatoric uncertainty is covered by the probability distribution used to define the likelihood function.

## References

- Blundell, C., et al. "Weight Uncertainty in Neural Networks." ICML, 2015.