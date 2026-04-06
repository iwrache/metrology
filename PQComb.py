import torch
from quairkit import Circuit
from quairkit.database import *
from quairkit.loss.measure import Measure
import os
import quairkit
import csv
import numpy as np
import matplotlib.pyplot as plt
import time

start_time = time.time()

# ——————————————————————————————————————————————
# configuration
quairkit.set_dtype("complex128")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

num_ancilla = 2
num_qubits = 1 + num_ancilla

seeds = [1055]
a_values = [i/10 for i in range(0, 11)]

# 理论 SDP QFI 值
SDP_values = [
    3.999999999999413358e+00,
    3.647713655131384680e+00,
    3.290412888058352081e+00,
    2.927307194530376133e+00,
    2.557377812197175970e+00,
    2.179266697983613721e+00,#2.179264e+00 (a=0.5)
    1.791080202345242789e+00,
    1.390004210472442381e+00,#1.390003e+00
    9.714157302115230541e-01,
    5.259720030529282386e-01,
    2.612197786825667175e-21
]

print(f"Configuration: num_ancilla={num_ancilla}, num_qubits={num_qubits}")
print(f"Using fixed seed: {seeds}")

# ——————————————————————————————————————————————
def run_once(seed, a):
    quairkit.set_seed(seed)

    # 只用两次 U：两层带噪声+oracle，最后一层测量前的pan universal_qudits
    V0 = Circuit(num_qubits)
    V0.universal_qudits(list(range(num_qubits)))
    V1 = Circuit(num_qubits)
    V1.universal_qudits(list(range(num_qubits)))
    V2 = Circuit(num_qubits)
    V2.universal_qudits(list(range(num_qubits)))

    params = torch.tensor([1.0], dtype=torch.float32, requires_grad=True)

    optimizer = torch.optim.AdamW(
        list(V0.parameters()) +
        list(V1.parameters()) +
        list(V2.parameters()) +
        [params],
        lr=0.6,
        weight_decay=1e-3
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.99, patience=3
    )

    def get_probs(p_tensor):
        H = p_tensor * z() / 2
        U = torch.matrix_exp(-1j * H)
        cir = Circuit(num_qubits)

        # first layer
        cir.extend(V0)
        cir.amplitude_damping(gamma=a, qubits_idx=[0])
        cir.oracle(U, [0])

        # second layer
        cir.extend(V1)
        cir.amplitude_damping(gamma=a, qubits_idx=[0])
        cir.oracle(U, [0])

        # final layer (测量前的可变测量基)
        cir.extend(V2)

        state = cir()
        meas = Measure("z" * num_qubits)
        probs = meas(state, qubits_idx=list(range(num_qubits))).view(-1)
        # clamp -> normalize
        probs = torch.clamp(probs, min=1e-7)
        probs = probs / probs.sum()
        return probs

    def loss_and_fisher(p_tensor):
        probs = get_probs(p_tensor)
        jac = torch.autograd.functional.jacobian(
            get_probs, p_tensor, create_graph=True
        ).squeeze(-1)
        F = (jac**2 / probs).sum()
        loss = -F
        return loss, F

    # train loop
    best_F = float('-inf')  # 记录最优 F
    for epoch in range(1, 2000):
        optimizer.zero_grad()
        loss, F = loss_and_fisher(params)
        loss.backward()
        optimizer.step()
        scheduler.step(loss)

        # 更新最优 F
        if F.item() > best_F:
            best_F = F.item()

        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:4d} | loss {loss:.3e} | F {F:.6e} | lr {lr:.2e}")
        if lr < 1e-5:
            print(f"Early stopping at epoch {epoch}")
            break

    print(f"Best F: {best_F:.6e} (a={a:.1f})")
    return best_F

# ——————————————————————————————————————————————
# run experiments
means, stds = [], []
for a in a_values:
    Fs = [run_once(s, a) for s in seeds]
    means.append(np.mean(Fs))
    stds.append(np.std(Fs))

# ——————————————————————————————————————————————
# plot results
plt.figure()
plt.errorbar(a_values, means, yerr=stds, marker='o', linestyle='-', label='Learned Fisher info')
plt.plot(a_values, SDP_values, marker='s', linestyle='--', label='SDP QFI bound')
plt.xlabel('Amplitude damping γ')
plt.ylabel('Fisher information')
plt.title('Comparison of learned FI vs. SDP QFI bound')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("/home/xiaoshi/project/metrology/fisher_info_comparison.pdf")

end_time = time.time()
print(f"Total execution time: {end_time - start_time:.2f} seconds")