import torch
import torch.nn as nn
import numpy as np
# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)
# ========================
# 1. 生成数据
# ========================
def generate_data(n_samples, t_min=0, t_max=np.pi):
    t_values = np.random.uniform(t_min, t_max, n_samples)
    p0 = np.cos(t_values/2) ** 2
    p1 = 1 - p0
    return t_values, p0, p1




# ========================
# 2. 神经网络（可调输入维度）
# ========================
class SimpleNN(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),  
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    
    def forward(self, x):
        return self.network(x)

# ========================
# 3. 配置
# ========================
USE_NLAYERS_INPUT = True  # True: 3维输入 (p0, p1, n_layers)，False: 2维输入 (p0, p1)
N_LAYERS = 1

input_dim = 3 if USE_NLAYERS_INPUT else 2
model = SimpleNN(input_dim=input_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.MSELoss()

# ========================
# 4. 生成训练数据
# ========================
t_train, p0_train, p1_train = generate_data(500)

if USE_NLAYERS_INPUT:
    X_train = torch.tensor(np.stack([p0_train, p1_train, np.full_like(p0_train, N_LAYERS)], axis=1), dtype=torch.float32)
else:
    X_train = torch.tensor(np.stack([p0_train, p1_train], axis=1), dtype=torch.float32)

y_train = torch.tensor(t_train, dtype=torch.float32).unsqueeze(1)

# ========================
# 5. 训练
# ========================
for epoch in range(2000):
    pred = model(X_train)
    loss = criterion(pred, y_train)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 200 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.6f}")

# ========================
# 6. 测试
# ========================
test_t = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, np.pi])
test_p0 = np.cos(N_LAYERS * test_t / 2) ** 2
test_p1 = 1 - test_p0

if USE_NLAYERS_INPUT:
    X_test = torch.tensor(np.stack([test_p0, test_p1, np.full_like(test_p0, N_LAYERS)], axis=1), dtype=torch.float32)
else:
    X_test = torch.tensor(np.stack([test_p0, test_p1], axis=1), dtype=torch.float32)

model.eval()
with torch.no_grad():
    pred_t = model(X_test).squeeze().numpy()

print("\n" + "="*60)
print(f"{'True t':>10} | {'Pred t':>10} | {'Error':>10} | {'p0':>10} | {'p1':>10}")
print("-"*60)
for i in range(len(test_t)):
    error = abs(test_t[i] - pred_t[i])
    print(f"{test_t[i]:>10.4f} | {pred_t[i]:>10.4f} | {error:>10.4f} | {test_p0[i]:>10.4f} | {test_p1[i]:>10.4f}")