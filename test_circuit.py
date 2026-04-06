import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

t_min = 0.9
t_max = 1.1
n_layers = 1
# ==================== Data Generation ====================
def generate_data(n_samples):
    t = np.random.uniform(t_min, t_max, n_samples)
    x1 = np.cos(t) ** 2
    x2 = np.sin(t) ** 2
    x3 = np.full_like(t, fill_value=n_layers, dtype=float)
    X = np.column_stack([x1, x2, x3])
    y = t.reshape(-1, 1)
    return torch.FloatTensor(X), torch.FloatTensor(y), t

# Generate training and test sets
X_train, y_train, t_train = generate_data(500)
X_test, y_test, t_test = generate_data(100)

print("=" * 50)
print("Dataset Information")
print("=" * 50)
print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")
print(f"Input dimension: {X_train.shape[1]}")
print(f"Range of t: [0, pi] = [0, {np.pi/2:.4f}]")

# ==================== Model Definition ====================
class Net(nn.Module):
    def __init__(self, hidden_dim=64):
        super(Net, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x):
        return self.network(x)

# Create model
hidden_dim = 64
model = Net(hidden_dim=hidden_dim)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

print(f"\nModel structure: 2 -> {hidden_dim} -> {hidden_dim} -> {hidden_dim//2} -> 1")
print(f"Activation function: Tanh")
print(f"Loss function: MSE")

# ==================== Training ====================
print("\n" + "=" * 50)
print("Start Training")
print("=" * 50)

epochs = 2000
losses = []

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    
    if (epoch + 1) % 200 == 0:
        print(f'Epoch [{epoch+1:4d}/{epochs}], Loss: {loss.item():.6f}')

# ==================== Testing and Evaluation ====================
print("\n" + "=" * 50)
print("Test Results")
print("=" * 50)

model.eval()
with torch.no_grad():
    train_pred = model(X_train)
    test_pred = model(X_test)
    
    train_loss = criterion(train_pred, y_train)
    test_loss = criterion(test_pred, y_test)
    
    # Calculate RMSE
    train_rmse = torch.sqrt(train_loss)
    test_rmse = torch.sqrt(test_loss)
    
    # Calculate MAE
    train_mae = torch.mean(torch.abs(train_pred - y_train))
    test_mae = torch.mean(torch.abs(test_pred - y_test))

print(f"Training MSE Loss: {train_loss.item():.6f}")
print(f"Test MSE Loss: {test_loss.item():.6f}")
print(f"Training RMSE: {train_rmse.item():.6f}")
print(f"Test RMSE: {test_rmse.item():.6f}")
print(f"Training MAE: {train_mae.item():.6f}")
print(f"Test MAE: {test_mae.item():.6f}")

# ==================== Key Problem Analysis ====================
print("\n" + "=" * 50)
print("Key Problem Analysis")
print("=" * 50)



# Specific example
t_example = 0.5
t_mirror = np.pi/2 - t_example
x_example = np.array([[np.cos(t_example)**2, np.sin(t_example)**2, n_layers]])
x_mirror = np.array([[np.cos(t_mirror)**2, np.sin(t_mirror)**2, n_layers]])

print(f"\n   Example:")
print(f"   t = {t_example:.4f}: input = ({x_example[0,0]:.4f}, {x_example[0,1]:.4f}, {x_example[0,2]:.4f})")
print(f"   t = pi-{t_example:.4f} = {t_mirror:.4f}: input = ({x_mirror[0,0]:.4f}, {x_mirror[0,1]:.4f}, {x_mirror[0,2]:.4f})")
print(f"   The two inputs are identical!")

with torch.no_grad():
    pred_example = model(torch.FloatTensor(x_example)).item()
print(f"   Model prediction: {pred_example:.4f}")
print(f"   Theoretical optimum (mean of two targets): {(t_example + t_mirror)/2:.4f} = pi/2 = {np.pi/2:.4f}")

# Analyze prediction distribution
print(f"\n3. Prediction distribution analysis:")
print(f"   Prediction mean: {test_pred.mean().item():.4f}")
print(f"   Prediction std: {test_pred.std().item():.4f}")
print(f"   Prediction range: [{test_pred.min().item():.4f}, {test_pred.max().item():.4f}]")
print(f"   Theoretical center pi/2: {np.pi/2:.4f}")

# ==================== Visualization ====================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 1. Training loss curve
axes[0, 0].plot(losses, 'b-', linewidth=0.5)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('MSE Loss')
axes[0, 0].set_title('Training Loss Curve')
axes[0, 0].set_yscale('log')
axes[0, 0].grid(True, alpha=0.3)

# 2. Predicted vs True values
axes[0, 1].scatter(t_test, test_pred.numpy(), alpha=0.6, s=30, label='Predictions')
axes[0, 1].plot([t_min, t_max], [t_min, t_max], 'r--', linewidth=2, label='Ideal line y=x')
axes[0, 1].axhline(y=np.pi/2, color='g', linestyle=':', linewidth=2, label=f'pi/2 = {np.pi/2:.2f}')
axes[0, 1].set_xlabel('True t')
axes[0, 1].set_ylabel('Predicted t')
axes[0, 1].set_title('Test Set: Predicted vs True')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].set_xlim([0, np.pi/2])
axes[0, 1].set_ylim([0, np.pi/2])

# 3. Symmetry demonstration
# 原来的密集 t
t_dense = np.linspace(t_min, t_max, 200)

# 构造第三列恒为 n_layer
x1 = np.cos(t_dense) ** 2
x2 = np.sin(t_dense) ** 2
x3 = np.full_like(t_dense, fill_value=n_layers, dtype=float)

X_dense = np.column_stack([x1, x2, x3])  # shape (200, 3)
with torch.no_grad():
    pred_dense = model(torch.FloatTensor(X_dense)).numpy().flatten()

axes[1, 0].plot(t_dense, pred_dense, 'b-', linewidth=2, label='Model prediction')
axes[1, 0].plot(t_dense, t_dense, 'r--', linewidth=2, label='Ideal line y=x')
axes[1, 0].axhline(y=np.pi/2, color='g', linestyle=':', linewidth=2, label=f'pi/2 = {np.pi/2:.2f}')
axes[1, 0].axvline(x=np.pi/2, color='orange', linestyle=':', linewidth=1)
axes[1, 0].set_xlabel('True t')
axes[1, 0].set_ylabel('Predicted t')
axes[1, 0].set_title('Model Output on [0, pi] (Symmetry Problem)')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 4. Error distribution
errors = (test_pred.numpy().flatten() - t_test)
axes[1, 1].hist(errors, bins=20, edgecolor='black', alpha=0.7)
axes[1, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
axes[1, 1].set_xlabel('Prediction Error (Pred - True)')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_title(f'Error Distribution (mean={errors.mean():.4f}, std={errors.std():.4f})')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nFigure saved as 'training_results.png'")