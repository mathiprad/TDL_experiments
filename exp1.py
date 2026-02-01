"""
Compare a full 2-layer network trained by SGD vs its Random Features (RF) counterpart on learning a polynomial 
distribution, and track the "lazy training / coupling" mechanism via the relative movement of first-layer weights.

Setup (faithful to the spirit of the paper):
- Data: x uniform in the unit ball in R^d, labels y = sign(P(x)) for a low-degree polynomial P.
- Model: f(x) = sum_i u_i * exp(<w_i, x>) (no bias terms).
- Full network: train both W and u
- RF model: freeze W at initialization and train only u
- Metrics:
    1) test hinge loss vs r
    2) relative movement ||W_T - W_0|| / ||W_0|| vs r
"""



import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt


# PARAMETERS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
D = 5
R_LIST = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
T_STEPS = 5000
N_TRAIN, N_TEST = 5000, 1000


# EXPERIMENT

def get_data(d, n):
    """generates (x, y) st. ||x|| <= 1 and y binary via P(x)"""

    x = torch.randn(n, d).to(DEVICE)
    x = x / x.norm(dim=1, keepdim=True) * torch.rand(n, 1).to(DEVICE)**(1/d)

    # target
    def P(data):
        return data[:, 0]**2 + data[:, 1] - 0.2

    p_vals = P(x).unsqueeze(1)
    y = torch.sign(p_vals)
    y[y == 0] = 1

    # oracle loss
    oracle_loss = torch.mean(torch.clamp(1 - y * p_vals, min=0)).item()

    return x, y, oracle_loss

class PerfectNet(nn.Module):
    """same architecture as in the paper (no bias in neurons)"""
    def __init__(self, d, r):
        super().__init__()
        # W_0 ~ U([-1/sqrt(d), 1/sqrt(d)]^d)
        limit = 1.0 / np.sqrt(d)
        self.w0 = torch.empty(r, d).uniform_(-limit, limit).to(DEVICE)
        self.w = nn.Parameter(self.w0.clone())
        # U_0 = 0
        self.u = nn.Parameter(torch.zeros(1, r))

    def forward(self, x):
        # exp activation
        return (torch.exp(x @ self.w.t())) @ self.u.t()

def train_experiment(r, data, train_W=True):
    x_train, y_train, x_test, y_test, _ = data
    model = PerfectNet(D, r).to(DEVICE)

    lr = 0.2 / np.sqrt(r)

    params = model.parameters() if train_W else [model.u]
    optimizer = optim.SGD(params, lr=lr)
    if not train_W: model.w.requires_grad = False

    def hinge_loss(y_pred, y_true):
        return torch.mean(torch.clamp(1 - y_pred * y_true, min=0))

    for _ in range(T_STEPS):
        optimizer.zero_grad()
        loss = hinge_loss(model(x_train), y_train)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_test_loss = hinge_loss(model(x_test), y_test).item()
        # weights movement ||W_T - W_0|| / ||W_0||
        weight_movement = torch.norm(model.w - model.w0).item() / torch.norm(model.w0).item()

    return final_test_loss, weight_movement

train_data = get_data(D, N_TRAIN)
test_data = get_data(D, N_TEST)
full_data = (train_data[0], train_data[1], test_data[0], test_data[1], test_data[2])
oracle_baseline = test_data[2]

res_sgd, res_rf, movement = [], [], []

for r in R_LIST:
    loss_sgd, move = train_experiment(r, full_data, train_W=True)
    loss_rf, _ = train_experiment(r, full_data, train_W=False)

    res_sgd.append(loss_sgd)
    res_rf.append(loss_rf)
    movement.append(move)
    print(f"r={r:5} | SGD Loss: {loss_sgd:.4f} | RF Loss: {loss_rf:.4f} | Move: {move:.4f}")


# PLOTS

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# subplot 1: SGD vs RF
ax1.plot(R_LIST, res_sgd, 'go-', linewidth=2, label='Réseau Complet (SGD)')
ax1.plot(R_LIST, res_rf, 'rs--', linewidth=2, label='Random Features (RF)')
ax1.axhline(y=oracle_baseline, color='blue', linestyle=':', label='Minimum Théorique (Oracle P)')
ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xlabel('Nombre de neurones r', fontsize=12)
ax1.set_ylabel('Hinge Loss', fontsize=12)
ax1.set_title('Convergence : SGD vs RF vs Oracle', fontsize=13)
ax1.grid(True, which="both", ls="-", alpha=0.3)
ax1.legend()

# subplot 2: weights movement vs r
ax2.plot(R_LIST, movement, 'bo-', linewidth=2)
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_xlabel('Nombre de neurones r', fontsize=12)
ax2.set_ylabel('Distance ||W_T - W_0||/||W_0||', fontsize=12)
ax2.set_title('Mécanisme : Mouvement des poids vs r', fontsize=13)
ax2.grid(True, which="both", ls="-", alpha=0.3)

plt.tight_layout()
plt.show()