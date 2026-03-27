import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

weight = 0.8
bias = 0.2

x = torch.linspace(0, 100, 100).unsqueeze(1)
noise = torch.randn(x.size()) * 0.05
y = weight * x + bias + noise
print(x.shape, type(x))
print(y.shape, type(y))
data = TensorDataset(x, y)
bs = 16

trainLoader = DataLoader(
    dataset = data,
    batch_size = bs,
    shuffle= True
)

class LinearRegression(nn.Module):
    def __init__(self):
        super(LinearRegression, self).__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

model = LinearRegression()
criterion = nn.MSELoss()
optims = optim.SGD(model.parameters(), lr=0.0001)

epoch = 100

for e in range(epoch):
    model.train()
    for x, y in trainLoader:
        pred = model(x)
        loss = criterion(pred, y)

        optims.zero_grad()
        loss.backward()
        optims.step()
        
    if (e + 1) % 20 == 0:
        print(f"Epoch {e+1}/{e} | Loss: {loss.item():.4f}")


print(f"Parameter Model: Weight={model.linear.weight.item():.4f}, Bias={model.linear.bias.item():.4f}")

model.eval()
newX = torch.tensor([[90]])
print(f"Data: {newX}\nPredict: {model(newX.float())}")

