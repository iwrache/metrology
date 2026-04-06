import torch
import torch.nn as nn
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

torch.set_default_dtype(torch.float64)

num_ancilla = 0
num_qubits = 1 + num_ancilla

seeds = [i for i in range(1)]
a_values = [0.0]  # amplitude damping gamma

# t的取值范围
T_MIN = 0.0
T_MAX = np.pi

# 训练集配置
N_TRAIN = 500
BATCH_SIZE = 32

# ========== 固定 n_layers ==========
N_LAYERS = 1

# ========== 用户自定义的测试 t 值 ==========
TEST_T_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, np.pi])

# ========== 模型保存路径 ==========
SAVE_DIR = "/home/xiaoshi/project/metrology/models"
os.makedirs(SAVE_DIR, exist_ok=True)

print(f"Configuration: num_ancilla={num_ancilla}, num_qubits={num_qubits}")
print(f"t range: [{T_MIN}, {T_MAX}]")
print(f"Training set size: {N_TRAIN}, Batch size: {BATCH_SIZE}")
print(f"Fixed n_layers: {N_LAYERS}")
print(f"Test t values: {TEST_T_VALUES}")
print(f"Using seeds: {seeds}")


# ——————————————————————————————————————————————
class ClassicalNN(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(3, hidden_dim),  # 输入: [p0, p1, n_layers]
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x):
        return self.network(x)


# ——————————————————————————————————————————————
def get_model_path(n_layers, seed):
    """获取模型保存路径"""
    return os.path.join(SAVE_DIR, f"model_classical_n{n_layers}_seed{seed}.pt")


def get_probs(t, n_layers, gamma=0.0):
    """
    直接调用 Oracle 并测量，无可训练量子参数
    
    Args:
        t: 参数值
        n_layers: Oracle 调用次数
        gamma: amplitude damping 噪声参数
    
    Returns:
        probs: 测量概率分布
    """
    # 固定的哈密顿量 H = X/2
    H = x() / 2
    U = torch.matrix_exp(-1j * H * t)
    
    cir = Circuit(num_qubits)
    
    # 调用 n_layers 次 Oracle
    for _ in range(n_layers):
        if gamma > 0:
            cir.amplitude_damping(gamma=gamma, qubits_idx=[0])
        cir.oracle(U, [0])
    
    state = cir()
    meas = Measure("z" * num_qubits)
    probs = meas(state, qubits_idx=list(range(num_qubits))).view(-1)
    
    probs = torch.clamp(probs, min=1e-7)
    probs = probs / probs.sum()
    
    return probs


def load_model(n_layers, seed):
    """
    尝试加载模型（只有经典神经网络）
    """
    model_path = get_model_path(n_layers, seed)
    
    if not os.path.exists(model_path):
        print(f"[seed={seed}] Model file not found: {model_path}")
        return False, None
    
    try:
        print(f"[seed={seed}] Loading model from: {model_path}")
        checkpoint = torch.load(model_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
        
        classical_nn = ClassicalNN(hidden_dim=64).double()
        classical_nn.load_state_dict(checkpoint['classical_nn_state_dict'])
        classical_nn.eval()
        
        print(f"[seed={seed}] Model loaded successfully!")
        print(f"  - Final train loss: {checkpoint.get('final_train_loss', 'N/A')}")
        
        return True, classical_nn
        
    except Exception as e:
        print(f"[seed={seed}] Failed to load model: {e}")
        return False, None


# ——————————————————————————————————————————————
def run_once(seed, gamma, n_layers, test_t_values):
    """
    n_layers: 调用 Oracle 的次数
    test_t_values: 用户指定的测试 t 值
    """
    quairkit.set_seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ========== 尝试加载模型 ==========
    loaded, classical_nn = load_model(n_layers, seed)
    
    if loaded:
        train_losses = []
        final_train_loss = None
    else:
        print(f"[seed={seed}] Training new model...")
        
        classical_nn = ClassicalNN(hidden_dim=64).double()
        
        optimizer = torch.optim.Adam(classical_nn.parameters(), lr=0.01)
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.9, patience=50
        )

        def compute_batch_loss(t_batch):
            probs_list = []
            t_list = []
            
            for t in t_batch:
                probs = get_probs(t, n_layers, gamma)
                probs_real = probs.real
                if probs_real.dtype != torch.float64:
                    probs_real = probs_real.double()
                probs_list.append(probs_real)
                t_list.append(t)
            
            probs_batch = torch.stack(probs_list, dim=0)
            
            n_layers_tensor = torch.full((probs_batch.shape[0], 1), float(n_layers), 
                                        dtype=torch.float64, device=probs_batch.device)
            
            input_batch = torch.cat([probs_batch, n_layers_tensor], dim=1)
            
            t_true = torch.tensor(t_list, dtype=torch.float64).unsqueeze(1)
            
            if input_batch.device != t_true.device:
                t_true = t_true.to(input_batch.device)
            
            t_pred = classical_nn(input_batch)
            
            loss = torch.mean((t_pred - t_true) ** 2)
            
            return loss

        # 生成固定的训练集
        train_t_values = np.random.uniform(T_MIN, T_MAX, size=N_TRAIN)
        
        # 训练循环
        best_loss = float('inf')
        n_epochs = 2000
        train_losses = []
        
        for epoch in range(1, n_epochs + 1):
            optimizer.zero_grad()
            classical_nn.train()
            
            batch_indices = np.random.choice(N_TRAIN, size=BATCH_SIZE, replace=False)
            t_samples = train_t_values[batch_indices]
            
            loss = compute_batch_loss(t_samples)
            
            loss.backward()
            optimizer.step()
            scheduler.step(loss)
            
            train_losses.append(loss.item())

            if loss.item() < best_loss:
                best_loss = loss.item()

            lr = optimizer.param_groups[0]["lr"]
            if epoch % 200 == 0 or epoch <= 5:
                print(f"[n={n_layers}, seed={seed}] "
                      f"Epoch {epoch:4d} | loss {loss:.6f} | lr {lr:.2e}")
            
            if lr < 1e-7:
                print(f"[n={n_layers}, seed={seed}] Early stopping at epoch {epoch}")
                break

        # 计算最终训练 loss
        classical_nn.eval()
        with torch.no_grad():
            total_train_loss = 0.0
            n_batches = (N_TRAIN + BATCH_SIZE - 1) // BATCH_SIZE
            for i in range(n_batches):
                start_idx = i * BATCH_SIZE
                end_idx = min((i + 1) * BATCH_SIZE, N_TRAIN)
                batch_t = train_t_values[start_idx:end_idx]
                
                probs_list = []
                for t in batch_t:
                    probs = get_probs(t, n_layers, gamma)
                    probs_real = probs.real
                    if probs_real.dtype != torch.float64:
                        probs_real = probs_real.double()
                    probs_list.append(probs_real)
                
                probs_batch = torch.stack(probs_list, dim=0)
                
                n_layers_tensor = torch.full((probs_batch.shape[0], 1), float(n_layers),
                                            dtype=torch.float64, device=probs_batch.device)
                input_batch = torch.cat([probs_batch, n_layers_tensor], dim=1)
                
                t_true = torch.tensor(batch_t, dtype=torch.float64).unsqueeze(1)
                if input_batch.device != t_true.device:
                    t_true = t_true.to(input_batch.device)
                
                t_pred = classical_nn(input_batch)
                batch_loss = torch.mean((t_pred - t_true) ** 2).item()
                total_train_loss += batch_loss * len(batch_t)
            
            final_train_loss = total_train_loss / N_TRAIN
            print(f"[n={n_layers}, seed={seed}] "
                  f"Final training loss: {final_train_loss:.6f}")

        # ========== 保存模型（只保存经典 NN）==========
        save_path = get_model_path(n_layers, seed)
        
        checkpoint = {
            'seed': seed,
            'n_layers': n_layers,
            'gamma': gamma,
            'classical_nn_state_dict': classical_nn.state_dict(),
            'final_train_loss': final_train_loss,
            'T_MIN': T_MIN,
            'T_MAX': T_MAX,
        }
        
        torch.save(checkpoint, save_path)
        print(f"[seed={seed}] Model saved to: {save_path}")

    # ——————————————————————————————————————————————
    # 测试评估
    predictions = []
    probs_list = []

    classical_nn.eval()
    with torch.no_grad():
        for t in test_t_values:
            probs = get_probs(t, n_layers, gamma)
            probs_real = probs.real
            if probs_real.dtype != torch.float64:
                probs_real = probs_real.double()
            
            probs_numpy = probs_real.cpu().numpy()
            probs_list.append(probs_numpy)
            
            n_layers_tensor = torch.tensor([[float(n_layers)]], 
                                            dtype=torch.float64, device=probs_real.device)
            probs_input = probs_real.unsqueeze(0)
            input_tensor = torch.cat([probs_input, n_layers_tensor], dim=1)
            
            t_pred = classical_nn(input_tensor).item()
            predictions.append(t_pred)
    
    predictions = np.array(predictions)
    probs_array = np.array(probs_list)
    
    # 计算评估指标
    mae = np.mean(np.abs(predictions - test_t_values))
    mse = np.mean((predictions - test_t_values) ** 2)
    rmse = np.sqrt(mse)
    
    print(f"[n={n_layers}, seed={seed}] Test MAE: {mae:.4f} | RMSE: {rmse:.4f}")
    
    # 打印每个测试点的结果
    print(f"\n  {'True t':>10} | {'Pred t':>10} | {'Error':>10} | {'p0':>10} | {'p1':>10}")
    print(f"  {'-'*60}")
    for i, (t_true, t_pred) in enumerate(zip(test_t_values, predictions)):
        p0, p1 = probs_array[i]
        print(f"  {t_true:10.4f} | {t_pred:10.4f} | {abs(t_pred - t_true):10.4f} | {p0:10.6f} | {p1:10.6f}")
    
    return mae, rmse, test_t_values, predictions, probs_array, train_losses


# ——————————————————————————————————————————————
# 运行实验
print(f"\n{'='*60}")
print(f"Running experiments with n={N_LAYERS} layers (Oracle only, no trainable quantum params)")
print(f"{'='*60}\n")

all_seed_results = []
mae_list = []
rmse_list = []

last_test_t = None
last_predictions = None
last_probs = None
last_train_losses = None

for s in seeds:
    mae, rmse, test_t, predictions, probs_array, train_losses = run_once(s, a_values[0], N_LAYERS, TEST_T_VALUES)
    mae_list.append(mae)
    rmse_list.append(rmse)
    all_seed_results.append((s, mae, rmse, probs_array))
    last_test_t = test_t
    last_predictions = predictions
    last_probs = probs_array
    last_train_losses = train_losses

mean_mae = np.mean(mae_list)
std_mae = np.std(mae_list)
mean_rmse = np.mean(rmse_list)
std_rmse = np.std(rmse_list)

# ——————————————————————————————————————————————
# 保存结果
with open(os.path.join(SAVE_DIR, f"classical_only_n{N_LAYERS}_results.csv"), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['seed', 'MAE', 'RMSE'])
    for (seed, mae, rmse, _) in all_seed_results:
        writer.writerow([seed, mae, rmse])

# 保存详细测试结果
with open(os.path.join(SAVE_DIR, f"classical_only_n{N_LAYERS}_test_detailed.csv"), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['true_t', 'pred_t', 'error', 'p0', 'p1'])
    for i, (t_true, t_pred) in enumerate(zip(last_test_t, last_predictions)):
        p0, p1 = last_probs[i]
        error = abs(t_pred - t_true)
        writer.writerow([t_true, t_pred, error, p0, p1])

# ——————————————————————————————————————————————
# 绘图
if last_train_losses and len(last_train_losses) > 0:
    plt.figure(figsize=(8, 6))
    plt.plot(last_train_losses, linewidth=1)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Training Loss (MSE)', fontsize=12)
    plt.title(f'Training Loss (n={N_LAYERS}, Classical NN only)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"classical_only_n{N_LAYERS}_loss.pdf"))
    plt.close()

plt.figure(figsize=(8, 6))
plt.plot([T_MIN, T_MAX], [T_MIN, T_MAX], 'r--', label='Ideal: t\' = t', linewidth=2)
plt.scatter(last_test_t, last_predictions, s=80, c='blue', label='Predicted t\'', zorder=5)
plt.xlabel('True t', fontsize=12)
plt.ylabel('Predicted t\'', fontsize=12)
plt.title(f'Parameter Estimation (n={N_LAYERS}, MAE={mean_mae:.4f}±{std_mae:.4f})', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, f"classical_only_n{N_LAYERS}_estimation.pdf"))
plt.close()

plt.figure(figsize=(10, 6))
plt.plot(last_test_t, last_probs[:, 0], 'b-o', label='p0', linewidth=2, markersize=6)
plt.plot(last_test_t, last_probs[:, 1], 'r-s', label='p1', linewidth=2, markersize=6)
plt.xlabel('True t', fontsize=12)
plt.ylabel('Probability', fontsize=12)
plt.title(f'Measurement Probabilities vs t (n={N_LAYERS})', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, f"classical_only_n{N_LAYERS}_probs.pdf"))
plt.close()

# ——————————————————————————————————————————————
# 打印最终结果
print(f"\n{'='*80}")
print(f"Summary (n_layers = {N_LAYERS}, Oracle only)")
print(f"{'='*80}")
print(f"Mean MAE: {mean_mae:.6f} ± {std_mae:.6f}")
print(f"Mean RMSE: {mean_rmse:.6f} ± {std_rmse:.6f}")
print(f"Number of seeds: {len(seeds)}")

print(f"\n{'='*80}")
print(f"Probs summary (last seed):")
print(f"{'='*80}")
print(f"  {'True t':>10} | {'p0':>12} | {'p1':>12}")
print(f"  {'-'*40}")
for i, t_true in enumerate(last_test_t):
    p0, p1 = last_probs[i]
    print(f"  {t_true:10.4f} | {p0:12.6f} | {p1:12.6f}")

end_time = time.time()
print(f"\nTotal execution time: {end_time - start_time:.2f} seconds")