#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 11/17/24 at 18:06:26

@author: jalcibar
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt


# Hyperparameters
batch_size = 64
learning_rate = 0.001
epochs = 20
n_samples = 10 # Number of samples to draw from the posterior for uncertainty estimation
# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')


# %% Load dataset

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

# %% Bayesian Convolutional Layers definition


class BayesianConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(BayesianConv2d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # Weight parameters
        self.weight_mu = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size).uniform_(-0.1, 0.1))
        self.weight_logvar = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size).uniform_(-3, -1))

        # Bias parameters
        self.bias_mu = nn.Parameter(torch.Tensor(out_channels).uniform_(-0.1, 0.1))
        self.bias_logvar = nn.Parameter(torch.Tensor(out_channels).uniform_(-3, -1))

    def forward(self, x):
        # Sample weights and biases from normal distribution
        weight = self.sample_weight()
        bias = self.sample_bias()

        # Convolution operation
        return F.conv2d(x, weight, bias, stride=self.stride, padding=self.padding)

    def sample_weight(self):
        # Sample weights from the Gaussian posterior
        return self.weight_mu + torch.exp(0.5 * self.weight_logvar) * torch.randn_like(self.weight_logvar).to(device)

    def sample_bias(self):
        # Sample biases from the Gaussian posterior
        return self.bias_mu + torch.exp(0.5 * self.bias_logvar) * torch.randn_like(self.bias_logvar).to(device)

    def kl_divergence(self):
        # Compute KL divergence for variational weights
        kl = 0.5 * torch.sum(
            self.weight_mu ** 2 + torch.exp(self.weight_logvar) - 1 - self.weight_logvar
        ) + 0.5 * torch.sum(
            self.bias_mu ** 2 + torch.exp(self.bias_logvar) - 1 - self.bias_logvar
        )
        return kl


# %% Bayesian Convolutional Neural Network (BCNN) definition

class BayesianCNN(nn.Module):
    def __init__(self):
        super(BayesianCNN, self).__init__()
        self.conv1 = BayesianConv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = BayesianConv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(-1, 64 * 7 * 7) # Flatten for the fully connected layer
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def kl_divergence(self):
        # Sum KL divergence for all Bayesian layers
        kl = self.conv1.kl_divergence() + self.conv2.kl_divergence()
        return kl

# %% Train the BCNN
def elbo_loss(output, target, kl_divergence, beta=1.0):
    # Cross-entropy loss (negative log-likelihood)
    nll = F.cross_entropy(output, target, reduction='mean')
    # ELBO loss
    elbo = nll + beta * kl_divergence / len(train_loader.dataset)
    return elbo


model = BayesianCNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)


def train(model, train_loader, optimizer, epochs):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

    optimizer.zero_grad()
    output = model(data)
    kl_divergence = model.kl_divergence()
    loss = elbo_loss(output, target, kl_divergence)
    loss.backward()
    optimizer.step()

    total_loss += loss.item()

    print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(train_loader)}")

train(model, train_loader, optimizer, epochs)

# %% Inference with Uncertainty Estimation

def predict_with_sampling(model, data, n_samples):
    model.eval()
    output_samples = []
    with torch.no_grad():
        for _ in range(n_samples):
            output_samples.append(model(data))  # Sample weights during each forward pass
    output_samples = torch.stack(output_samples)
    mean_output = torch.mean(output_samples, dim=0)
    std_output = torch.std(output_samples, dim=0)

    return mean_output, std_output

# Example: Get predictions and confidence intervals for a batch
examples = enumerate(test_loader)
batch_idx, (example_data, example_targets) = next(examples)
example_data = example_data.to(device)
# Perform inference with sampling
mean_output, std_output = predict_with_sampling(model, example_data, n_samples)
# Display a few images and their prediction confidence
plt.figure(figsize=(10, 5))
for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.imshow(example_data[i].cpu().numpy().squeeze(), cmap='gray')
    pred_prob = torch.softmax(mean_output[i], dim=0)  # Apply softmax to mean output
    pred_class = torch.argmax(pred_prob).item()  # Choose the class with highest probability
    plt.title(f'Pred: {pred_class}, Conf: {pred_prob.max():.2f}')
    plt.axis('off')
plt.show()