# Introduction

Neural Networks can be defined as a function ($f$) parameterized by \( \theta \) that maps inputs \( X \) to an output \( Y \). Given a dataset \( D=\{(x_i,y_i) : x_i \in X, y_i \in Y\}_{i=1}^n \) of iid observations, a network can be trained by maximizing the likelihood \( p(D|\theta) = \prod_{i=1}^n p(y_i | f_\theta(x_i)) \). Additionally, if we define a prior \( p(\theta) \) over the network parameters, we can estimate the posterior via Bayes' rule:

**The Cauchy-Schwarz Inequality**
$$\left( \sum_{k=1}^n a_k b_k \right)^2 \leq \left( \sum_{k=1}^n a_k^2 \right) \left( \sum_{k=1}^n b_k^2 \right)$$

$$
\begin{align*}
p(\theta | D) &= \frac{p(D|\theta)p(\theta)}{p(D)}
\end{align*}
$$

Where:
- \( p(\theta) \) - the prior distribution - represents knowledge about parameter \( \theta \) before the data \( D \) is seen.
- \( p(D|\theta) \) - the likelihood function - indicates the probability of obtaining the data \( D \) with that particular parameter setting \( \theta \).
- \( p(\theta|D) \) - the posterior distribution - represents the state of knowledge about parameters \( \theta \) after observing all the new information from \( D \).

The common challenge in Bayesian approaches is the normalization constant \( p(D) = \int p(D|\theta)p(\theta) d\theta \). With modern deep neural networks which can easily have millions of parameters, this integral is simply intractable. We therefore resort to approximating the posterior \( p(\theta|D) \) instead of computing it exactly. A common method is the maximum a posteriori (MAP) estimate:

$$
\begin{align*}
\theta_{MAP} &= \arg \max_\theta \prod_{i=1}^n p(y_i | f_\theta(x_i))p(\theta)
\end{align*}
$$

For numerical stability, it is common to work with the logarithm of the function:

$$
\begin{align*}
\theta_{MAP} &= \arg \max_\theta \sum_{i=1}^n \log p(y_i | f_\theta(x_i)) + \log p(\theta)
\end{align*}
$$

And, casting problems as minimizing an objective function results in minimizing the negative log likelihood:

$$
\begin{align*}
\theta_{MAP} &= \arg \min_\theta \sum_{i=1}^n -\log p(y_i | f_\theta(x_i)) - \log p(\theta)
\end{align*}
$$

Optimization is typically performed using tools like stochastic gradient descent. While this approach yields predictive models, it lacks uncertainty quantification around the parameter settings \( \theta \). A simple yet effective method for estimating this uncertainty is the Laplace Approximation.

# Laplace Approximation

Originally popularized by David MacKay in 1992, the Laplace approximation has seen a resurgence in application to modern deep neural networks. This section explains the method and its application to neural networks.

## Idea and Derivation

The goal is to approximate the intractable posterior distribution of the network weights \( \theta \) given the data \( D \). The Laplace approximation constructs a Gaussian distribution around the MAP estimate \( \theta_{MAP} \), with the covariance matrix capturing the curvature at this mode. The approach involves a second-order Taylor expansion around \( \theta_{MAP} \):

$$
\begin{align*}
\log p(\theta | D) &\approx \log p(\theta_{MAP} | D) - \frac{1}{2} (\theta - \theta_{MAP})^T \nabla^2_\theta f (\theta - \theta_{MAP})
\end{align*}
$$

Assuming \( \theta_{MAP} \) is a mode, the first derivative is zero, simplifying to:

$$
\begin{align*}
\log p(\theta | D) &\approx \log p(\theta_{MAP} | D) - \frac{1}{2} (\theta - \theta_{MAP})^T \nabla^2_\theta f (\theta - \theta_{MAP})
\end{align*}
$$

Exponentiating both sides gives:

$$
\begin{align*}
p(\theta | D) &\approx p(\theta_{MAP} | D) \exp \left( -\frac{1}{2} (\theta - \theta_{MAP})^T \nabla^2_\theta f (\theta - \theta_{MAP}) \right)
\end{align*}
$$

This resembles a Gaussian distribution:

$$
\begin{align*}
p(\theta | D) &\approx N(\theta_{MAP}, H^{-1})
\end{align*}
$$

Where \( H \) is the Hessian matrix at \( \theta_{MAP} \).

## The Hessian

For deep networks, the Hessian matrix is computationally expensive to calculate directly due to its size. Instead, it can be approximated using the Generalized Gauss-Newton matrix \( \tilde{H} \):

$$
\begin{align*}
\tilde{H} &= \sum_{n=1}^N J_n^T H_n J_n + \lambda I
\end{align*}
$$

Here \( J_n \) is the Jacobian of the model outputs w.r.t. parameters \( \theta \), and \( H_n \) is the Hessian of the negative log-likelihood w.r.t. the model outputs.

## Predictions

Predictions that include uncertainty estimates are derived from the posterior predictive distribution:

$$
\begin{align*}
p(y^* | x^*, D) &= \int p(y^* | x^*, \theta) p(\theta | D) d\theta
\end{align*}
$$

Using samples from the approximate posterior, we can approximate this distribution, improving accuracy through linearization of the model around the sampled parameters.
Model definitions and any scripts for model architecture.
