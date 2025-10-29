import torch
from robust_network import RobustNetwork

# Synthetic data
N, d_in, d_hidden, d_out = 256, 20, 64, 1
X = torch.randn(N, d_in)
true_w = torch.randn(d_in, d_out) * 0.1
T = X @ true_w + 0.05 * torch.randn(N, d_out)

def mse(y, t):
    return torch.mean((y - t) ** 2).item()

# 1) Baseline
net0 = RobustNetwork(d_in, d_hidden, d_out)
net0.learn(X, T, epochs=200, lr=1e-2)
print("Baseline MSE:", mse(net0(X).detach(), T))

# 2) L2 only
net1 = RobustNetwork(d_in, d_hidden, d_out)
net1.learn(X, T, epochs=200, lr=1e-2, l2_lambda=1e-3)
print("L2 MSE:", mse(net1(X).detach(), T))

# 3) Dropout only
net2 = RobustNetwork(d_in, d_hidden, d_out)
net2.learn(X, T, epochs=200, lr=1e-2, dropprob=0.2)
print("Dropout MSE:", mse(net2(X).detach(), T))

# 4) L2 + Dropout
net3 = RobustNetwork(d_in, d_hidden, d_out)
net3.learn(X, T, epochs=200, lr=1e-2, l2_lambda=1e-3, dropprob=0.2)
print("L2 + Dropout MSE:", mse(net3(X).detach(), T))
