#Practical 12 – Generative Adversarial Network (GAN)
import torch
from torch import nn
import matplotlib.pyplot as plt

G = nn.Sequential(nn.Linear(100,256),nn.ReLU(),
                  nn.Linear(256,784),nn.Tanh())

D = nn.Sequential(nn.Linear(784,256),nn.ReLU(),
                  nn.Linear(256,1),nn.Sigmoid())

g = torch.optim.Adam(G.parameters())
d = torch.optim.Adam(D.parameters())
b = nn.BCELoss()

for e in range(5):
    f = G(torch.randn(16,100))
    d.zero_grad()
    ld = b(D(torch.randn(16,784)),torch.ones(16,1))+b(D(f.detach()),torch.zeros(16,1))
    ld.backward()
    d.step()

    g.zero_grad()
    lg = b(D(f),torch.ones(16,1))
    lg.backward()
    g.step()
    print(ld.item(),lg.item())

plt.imshow(f[0].detach().reshape(28,28),cmap="gray")
plt.show()
