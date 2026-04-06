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
quairkit.set_device('cuda')
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

num_ancilla = 3
num_qubits = 1 + num_ancilla

seeds = [i for i in range(100)]  # 多个 seed
a_values = [0.0]  # 不考虑噪音，只测试 a=0

print(f"Configuration: num_ancilla={num_ancilla}, num_qubits={num_qubits}")
print(f"Using seeds: {seeds}")

# ——————————————————————————————————————————————
def run_once(seed, a, n_layers):
    """
    n_layers: 调用 U 的次数 (1 到 6)
    结构: [V0 + noise + U] + [V1 + noise + U] + ... + [V_{n_layers-1} + noise + U] + V_{n_layers}
    总共需要 n_layers+1 个 V 电路
    """
    quairkit.set_seed(seed)

    # 动态创建 n_layers+1 个可训练电路
    V_circuits = []
    for i in range(n_layers + 1):
        V = Circuit(num_qubits)
        V.universal_qudits(list(range(num_qubits)))
        V_circuits.append(V)

    params = torch.tensor([1.0], dtype=torch.float32, requires_grad=True)

    # 收集所有参数
    all_params = [params]
    for V in V_circuits:
        all_params.extend(list(V.parameters()))

    optimizer = torch.optim.AdamW(
        all_params,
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

        # n_layers 个中间层: [V_i + noise + U]
        for i in range(n_layers):
            cir.extend(V_circuits[i])
            cir.amplitude_damping(gamma=a, qubits_idx=[0])
            cir.oracle(U, [0])

        # 最后一层: 测量前的可变测量基
        cir.extend(V_circuits[n_layers])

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
    best_F = float('-inf')
    for epoch in range(1, 2000):
        optimizer.zero_grad()
        loss, F = loss_and_fisher(params)
        loss.backward()
        optimizer.step()
        scheduler.step(loss)

        if F.item() > best_F:
            best_F = F.item()

        lr = optimizer.param_groups[0]["lr"]
        if epoch % 100 == 0 or epoch < 10:  # 减少打印频率
            print(f"[ancilla={num_ancilla}, n={n_layers}, seed={seed}] Epoch {epoch:4d} | loss {loss:.3e} | F {F:.6e} | lr {lr:.2e}")
        
        if lr < 1e-5:
            print(f"[ancilla={num_ancilla}, n={n_layers}, seed={seed}] Early stopping at epoch {epoch}")
            break

    print(f"[ancilla={num_ancilla}, n={n_layers}, seed={seed}] Best F: {best_F:.6e} (a={a:.1f})")
    return best_F

# ——————————————————————————————————————————————
# 对 n=1 到 n=6 分别运行实验
n_range = range(1, 10)
results = {}  # 保存所有结果用于最后的对比图

for n_layers in n_range:
    print(f"\n{'='*60}")
    print(f"Running experiments with n={n_layers} layers")
    print(f"Theoretical QFI (n²): {n_layers**2}")
    print(f"{'='*60}\n")
    
    # 保存每个 a 值的所有 seed 结果
    all_seed_results = []  # 每个元素是 (a, seed, F) 的列表
    
    means, stds = [], []
    for a in a_values:
        Fs = []
        for s in seeds:
            F = run_once(s, a, n_layers)
            Fs.append(F)
            all_seed_results.append((a, s, F))  # 保存每个 seed 的结果
        
        means.append(np.mean(Fs))
        stds.append(np.std(Fs))
    
    results[n_layers] = {
        'means': means,
        'stds': stds,
        'theoretical': n_layers**2,  # 修正：理论值是 n²
        'all_seeds': all_seed_results  # 保存所有 seed 的详细结果
    }

    # ——————————————————————————————————————————————
    # 保存详细数据到 CSV（包含所有 seed 和 ancilla 信息）
    with open(f"/home/xiaoshi/project/metrology/data/results_ancilla{num_ancilla}_n{n_layers}_all_seeds.csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['num_ancilla', 'n_layers', 'a', 'seed', 'Fisher_Info', 'theoretical_QFI'])
        for (a, seed, F) in all_seed_results:
            writer.writerow([num_ancilla, n_layers, a, seed, F, n_layers**2])
    
    # 保存统计数据（均值和标准差）
    with open(f"/home/xiaoshi/project/metrology/data/results_ancilla{num_ancilla}_n{n_layers}_summary.csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['num_ancilla', 'n_layers', 'a', 'mean_F', 'std_F', 'theoretical_QFI', 'num_seeds'])
        for i, a in enumerate(a_values):
            writer.writerow([num_ancilla, n_layers, a, means[i], stds[i], n_layers**2, len(seeds)])

    # ——————————————————————————————————————————————
    # plot results for this n
    plt.figure(figsize=(8, 6))
    plt.errorbar(a_values, means, yerr=stds, marker='o', linestyle='-', 
                 label=f'Learned FI (n={n_layers}, ancilla={num_ancilla}, {len(seeds)} seeds)', 
                 capsize=5, markersize=8)
    plt.axhline(y=n_layers**2, color='red', linestyle='--', 
                label=f'Theoretical: n² = {n_layers**2}', linewidth=2)
    plt.xlabel('Amplitude damping γ', fontsize=12)
    plt.ylabel('Fisher information', fontsize=12)
    plt.title(f'Fisher Information (n={n_layers}, ancilla={num_ancilla}, no noise)', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.ylim([0, n_layers**2 * 1.2])  # 动态调整 y 轴范围
    plt.tight_layout()
    plt.savefig(f"/home/xiaoshi/project/metrology/data/fisher_info_ancilla{num_ancilla}_n{n_layers}_no_noise.pdf")
    plt.close()

# ——————————————————————————————————————————————
# 绘制所有 n 的对比图
plt.figure(figsize=(10, 7))

n_values = list(n_range)
learned_FI = [results[n]['means'][0] for n in n_values]  # a=0 的结果
learned_std = [results[n]['stds'][0] for n in n_values]  # a=0 的标准差
theoretical_FI = [n**2 for n in n_values]

plt.errorbar(n_values, learned_FI, yerr=learned_std, marker='o', linestyle='-', 
             label=f'Learned FI ({len(seeds)} seeds, ancilla={num_ancilla})', linewidth=2, markersize=10, 
             color='blue', capsize=5, capthick=2)
plt.plot(n_values, theoretical_FI, marker='s', linestyle='--', 
         label='Theoretical: n²', linewidth=2, markersize=10, color='red')

plt.xlabel('Number of U gates (n)', fontsize=13)
plt.ylabel('Fisher information', fontsize=13)
plt.title(f'Fisher Information vs Number of U gates (ancilla={num_ancilla}, no noise)', fontsize=15)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xticks(n_values)
plt.tight_layout()
plt.savefig(f"/home/xiaoshi/project/metrology/data/fisher_info_comparison_ancilla{num_ancilla}_all_n.pdf")

# ——————————————————————————————————————————————
# 保存总体对比数据
with open(f"/home/xiaoshi/project/metrology/data/comparison_ancilla{num_ancilla}_all_n.csv", 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['num_ancilla', 'n_layers', 'theoretical_QFI', 'mean_FI', 'std_FI', 'num_seeds'])
    for n in n_values:
        writer.writerow([num_ancilla, n, n**2, results[n]['means'][0], results[n]['stds'][0], len(seeds)])

# 打印对比表格
print(f"\n{'='*80}")
print(f"Summary Table (num_ancilla={num_ancilla}):")
print(f"{'='*80}")
print(f"{'n':>3} | {'Theoretical (n²)':>18} | {'Mean FI':>15} | {'Std FI':>10} | {'Ratio':>8}")
print(f"{'-'*80}")
for n in n_values:
    theoretical = n**2
    learned_mean = results[n]['means'][0]
    learned_std = results[n]['stds'][0]
    ratio = learned_mean / theoretical
    print(f"{n:3d} | {theoretical:18.6f} | {learned_mean:15.6f} | {learned_std:10.6f} | {ratio:8.4f}")
print(f"{'='*80}")
print(f"Number of ancilla qubits: {num_ancilla}")
print(f"Number of seeds: {len(seeds)}")

end_time = time.time()
print(f"\nTotal execution time: {end_time - start_time:.2f} seconds")