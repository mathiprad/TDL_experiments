"""
Random Features (RF) lower-bound experiment:
Estimate the minimum number of random ReLU features r_min needed to approximate
a single ReLU neuron in dimension d, under a coefficient constraint |u_i| <= U_MAX.

We:
1) Sample a target neuron f*(x) = ReLU(<w*, x> + b*) with ||w*|| = sqrt(d) and b*=0
2) Build a random-features model f_RF(x) = sum_i u_i ReLU(<w_i, x>)
   where w_i are random unit vectors and only u is trained (W is frozen).
3) For each d, we increase r until the average test MSE over N_SEEDS runs is below THRESHOLD.
4) Plot r_min vs d on a log scale and add an exponential trend fit.

Run with CUDA if possible, or lower D_LIST and N_SEEDS otherwise compute time will explode.
"""


import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt


# PARAMETERS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
D_LIST = range(2, 16)         # dimensions to test
THRESHOLD = 0.15              # success MSE threshold
U_MAX = 2.0                   # clip value |u_i| <= 2.0
T_STEPS = 1500                # optim step nb              
LR = 0.02
N_TRAIN, N_TEST = 5000, 1000
N_SEEDS = 15                  # 15 seeds to reduce variance


# EPERIMENT

def get_target_data(d):
    w_star = torch.randn(d, 1).to(DEVICE)
    w_star = w_star / w_star.norm() * np.sqrt(d)
    b_star = torch.zeros(1).to(DEVICE)
    x_train = torch.randn(N_TRAIN, d).to(DEVICE)
    y_train = torch.relu(x_train @ w_star + b_star)
    x_test = torch.randn(N_TEST, d).to(DEVICE)
    y_test = torch.relu(x_test @ w_star + b_star)
    return x_train, y_train, x_test, y_test

def train_rf_model(d, r, data):
    x_train, y_train, x_test, y_test = data
    W = torch.randn(d, r).to(DEVICE)
    W = W / W.norm(dim=0)
    u = nn.Parameter(torch.randn(r, 1).to(DEVICE) * 0.01)
    optimizer = optim.Adam([u], lr=LR)
    criterion = nn.MSELoss()
    for _ in range(T_STEPS):
        optimizer.zero_grad()
        y_pred = torch.relu(x_train @ W) @ u
        loss = criterion(y_pred, y_train)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            u.clamp_(-U_MAX, U_MAX)
    with torch.no_grad():
        test_mse = criterion(torch.relu(x_test @ W) @ u, y_test).item()
    return test_mse

final_results = []

for d in D_LIST:
    r = 4 
    found = False
    data_seeds = [get_target_data(d) for _ in range(N_SEEDS)]
    
    while not found and r <= 30000:
        seed_mses = []
        for s in range(N_SEEDS):
            torch.manual_seed(s)
            mse = train_rf_model(d, r, data_seeds[s])
            seed_mses.append(mse)
        
        avg_mse = np.mean(seed_mses)
        print(f"d={d:2} | r={r:5} | MSE={avg_mse:.4f}", end='\r')
        
        if avg_mse < THRESHOLD:
            final_results.append(r)
            print(f"\nd={d} -> r_min={r}")
            found = True
        else:
            # we increase r with a fine multiplicative grid to be precise for low dimensions
            r = int(r * 1.1) + 1 


# PLOTS

# experience results
plt.figure(figsize=(10, 6))
plt.plot(D_LIST, final_results, 'bo-', linewidth=2, markersize=6, label='Données expérimentales')

# exponential trend curve
x = np.array(D_LIST)
y = np.array(final_results)
fit = np.polyfit(x, np.log(y), 1)
plt.plot(x, np.exp(fit[1]) * np.exp(fit[0]*x), 'r--', alpha=0.6, label='Tendance exponentielle')

plt.yscale('log')
plt.xlabel('Dimension d', fontsize=12)
plt.ylabel('Nombre de neurones r_min (log scale)', fontsize=12)
plt.title(f'Complexité des Random Features : r_min vs Dimension\n(Seuil MSE < {THRESHOLD}, |u_i| <= {U_MAX})', fontsize=13)
plt.grid(True, which="both", ls="-", alpha=0.3)
plt.legend()
plt.show()