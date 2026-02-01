"""
Decorrelation mechanism experiment.
Estimate how the squared correlation between a "hard" oscillatory target ψ(<w*, x>)
and random ReLU features decays with dimension d.

We simulate:
- x ~ N(0, I_d)
- target t(x) = ψ(<w*, x>) centered
- random features f_i(x) = ReLU(<w_i, x>) centered, with ||w_i|| scaled ~ d
- measure mean squared correlation:
    E_i[ Corr(t, f_i)^2 ]

We average over multiple trials per dimension to reduce variance,
and fit an exponential decay exp(-c*d) in log-scale.
"""


import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt


# PARAMETERS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
D_LIST = range(20, 100, 5)   # d values computed
N_SAMPLES = 5000
N_FEATURES = 100             # random features nb per trial
N_TRIALS = 40                # averaging trials per dimension


# EXPERIMENT

def psi_paper(x, d):
    """psi function from the paper with a=d+1 to gain comuptational stability"""

    a = d + 1 
    res = torch.relu(x + a)
    n = torch.arange(1, a + 1, device=DEVICE)
    
    terms = torch.relu(x.unsqueeze(1) + a - 2 * n)
    signs = 2.0 * ((-1.0) ** n)
    res = res + torch.sum(terms * signs, dim=1)
    
    return res - 1

def compute_single_correlation(d):
    """computes squared corr estimation for one fixed d"""

    x = torch.randn(N_SAMPLES, d, device=DEVICE)
    
    w_star = torch.zeros(d, 1, device=DEVICE)
    w_star[0] = float(d) 
    
    proj_star = (x @ w_star).squeeze()
    target = psi_paper(proj_star, d)
    target = target - target.mean()
    
    W_rand = torch.randn(d, N_FEATURES, device=DEVICE)
    W_rand = W_rand / W_rand.norm(dim=0) * float(d)
    features = torch.relu(x @ W_rand)
    features = features - features.mean(dim=0)
    
    covariance = (features * target.unsqueeze(1)).mean(dim=0)
    var_f = (features**2).mean(dim=0)
    var_t = (target**2).mean()
    
    sq_corrs = (covariance**2) / (var_f * var_t + 1e-8)
    return sq_corrs.mean().item()

final_results = []
stds = []

for d in D_LIST:
    trial_vals = []
    for _ in range(N_TRIALS):
        trial_vals.append(compute_single_correlation(d))
    
    mean_val = np.mean(trial_vals)
    std_val = np.std(trial_vals)
    final_results.append(mean_val)
    stds.append(std_val)
    print(f"Dim {d:2} | Corr² moyenne: {mean_val:.2e} (std: {std_val:.2e})")


# PLOTS

plt.figure(figsize=(10, 6))
final_results = np.array(final_results)
stds = np.array(stds)

# show the std
plt.fill_between(D_LIST, final_results - stds, final_results + stds, color='m', alpha=0.1)
plt.plot(D_LIST, final_results, 'mo-', linewidth=2, label='Simulation (moyennée)')

# fit exponential curve
log_y = np.log(final_results)
slope, intercept = np.polyfit(D_LIST, log_y, 1)
plt.plot(D_LIST, np.exp(intercept + slope * np.array(D_LIST)), 
         'k--', alpha=0.6, label='Déclin théorique exp(-cd)')

plt.yscale('log')
plt.xlabel('Dimension d', fontsize=12)
plt.ylabel('Corrélation moyenne au carré (Log scale)', fontsize=12)
plt.title('Mécanisme de Décorrélation', fontsize=13)
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.legend()
plt.show()