# Probabilistic Models

Welcome to the repository dedicated to exploring and developing probabilistic models. Our projects cover a range of sophisticated methods aimed at leveraging the power of probability theory in machine learning. Below you will find a brief overview of the models we're working with, including Bayesian Neural Networks and Gaussian Processes, along with their respective sub-models and techniques.

## Bayesian Neural Networks (BNNs)

Bayesian Neural Networks incorporate Bayesian inference into neural networks, offering a robust framework for modeling uncertainty. We focus on several approaches to implement BNNs:

### Variational Inference (VI)
This technique approximates posterior distributions with a simpler, parameterized distribution, enabling efficient computation and scalability to large datasets.

### Markov Chain Monte Carlo (MCMC)
We use MCMC to sample from the posterior distribution of the network's weights, providing a robust measure of uncertainty in network predictions.

### Monte Carlo Dropout (MCD)
An approximation method that uses dropout layers in neural networks to perform Monte Carlo integration, estimating the uncertainty in the predictions.

### Deep Ensemble
We build multiple independent neural networks and aggregate their predictions, improving the model's performance and uncertainty estimates.

## Gaussian Process (GP)

Gaussian Processes are a Bayesian non-parametric approach used for regression and classification tasks:

### Standard Gaussian Process
We use GPs to define a prior over functions and make predictions by computing the posterior distribution over these functions given the data.

### Deep Gaussian Process (DGP)
An extension of GPs, DGPs are composed of multiple layers of Gaussian Processes, enhancing the model's capacity to capture complex structures in the data.

## Getting Started

To start using these models, clone the repository and follow the setup instructions below.

[//]: # (```bash)

[//]: # (git clone [repository-url])

[//]: # (cd probabilistic_models)

[//]: # (pip install -r requirements.txt)
