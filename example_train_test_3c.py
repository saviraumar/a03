import torch
import torch.nn as nn
from drop_layer import Dropout

class RobustNetwork(nn.Module):
    def __init__(self, in_features: int, hidden: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden, bias=True)
        self.do1 = Dropout(0.0)
        self.fc2 = nn.Linear(hidden, out_features, bias=True)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(X))
        h = self.do1(h)
        Y = self.fc2(h)
        return Y

    def learn(self, X, T, epochs=200, lr=1e-2, l2_lambda=0.0, dropprob=0.0,
              criterion=None, device=None):
        device = device or (X.device if hasattr(X, "device") else "cpu")
        self.to(device)
        X, T = X.to(device), T.to(device)
        if criterion is None:
            criterion = nn.MSELoss()

        self.train()
        for m in self.modules():
            if isinstance(m, Dropout):
                m.set_dropprob(dropprob)

        for _ in range(epochs):
            Y = self.forward(X)
            loss = criterion(Y, T)

            # L2 penalty
            l2_pen = torch.zeros((), device=device)
            for p in self.parameters():
                l2_pen = l2_pen + torch.sum(p ** 2)
            total_loss = loss + 0.5 * l2_lambda * l2_pen

            for p in self.parameters():
                if p.grad is not None:
                    p.grad.zero_()

            total_loss.backward()

            with torch.no_grad():
                for p in self.parameters():
                    p -= lr * p.grad

        # disable dropout after training
        self.eval()
        for m in self.modules():
            if isinstance(m, Dropout):
                m.set_dropprob(0.0)
        return self
