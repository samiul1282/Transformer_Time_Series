# %% [markdown]
# # Transformer for Time Series Forecasting
# ## A Beginner-Friendly Tutorial with Visualizations
# 
# This notebook will teach you how Transformers work for time series forecasting through hands-on coding and visualizations.

# %% [markdown]
# ## 1. Understanding the Problem
# 
# We'll predict future values of a time series using historical data.
# 
# **Input**: Historical time series values  
# **Output**: Future predictions

# %% [markdown]
# ## 2. Setup and Imports

# %%
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
import math
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Plot styling
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("Libraries imported successfully!")
print(f"PyTorch version: {torch.__version__}")

# %% [markdown]
# ## 3. Create Synthetic Time Series Data
# 
# Let's create a synthetic time series with multiple patterns to make it interesting:
# 1. Trend (upward trend)
# 2. Seasonality (daily and weekly patterns)
# 3. Some noise

# %%
def create_synthetic_timeseries(n_steps=1000):
    """Create a synthetic time series with trend, seasonality and noise."""
    # Time index
    t = np.arange(n_steps)
    
    # 1. Linear trend
    trend = 0.01 * t
    
    # 2. Daily seasonality (24-hour cycle)
    daily = 2 * np.sin(2 * np.pi * t / 24)
    
    # 3. Weekly seasonality (168-hour cycle)
    weekly = 1.5 * np.sin(2 * np.pi * t / 168 + np.pi/4)
    
    # 4. Random noise
    noise = np.random.normal(0, 0.5, n_steps)
    
    # Combine all components
    series = trend + daily + weekly + noise
    
    return series, t

# Create the time series
n_steps = 1000
series, time_index = create_synthetic_timeseries(n_steps)

# Create a DataFrame for easy plotting
df = pd.DataFrame({
    'Time': time_index,
    'Value': series,
    'Trend': 0.01 * time_index,
    'Daily': 2 * np.sin(2 * np.pi * time_index / 24),
    'Weekly': 1.5 * np.sin(2 * np.pi * time_index / 168 + np.pi/4)
})

# Plot the time series
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Full series
axes[0, 0].plot(df['Time'], df['Value'], label='Complete Series', alpha=0.7)
axes[0, 0].set_title('Complete Time Series')
axes[0, 0].set_xlabel('Time Step')
axes[0, 0].set_ylabel('Value')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# First 200 steps
axes[0, 1].plot(df['Time'][:200], df['Value'][:200], label='First 200 Steps', color='orange')
axes[0, 1].set_title('First 200 Time Steps (Zoom)')
axes[0, 1].set_xlabel('Time Step')
axes[0, 1].set_ylabel('Value')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Components
axes[1, 0].plot(df['Time'][:168], df['Trend'][:168], label='Trend', alpha=0.7)
axes[1, 0].plot(df['Time'][:168], df['Daily'][:168], label='Daily Seasonality', alpha=0.7)
axes[1, 0].plot(df['Time'][:168], df['Weekly'][:168], label='Weekly Seasonality', alpha=0.7)
axes[1, 0].set_title('Time Series Components (First Week)')
axes[1, 0].set_xlabel('Time Step')
axes[1, 0].set_ylabel('Value')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Histogram
axes[1, 1].hist(df['Value'], bins=50, edgecolor='black', alpha=0.7)
axes[1, 1].set_title('Distribution of Values')
axes[1, 1].set_xlabel('Value')
axes[1, 1].set_ylabel('Frequency')

plt.tight_layout()
plt.show()

print(f"Time series statistics:")
print(f"Mean: {series.mean():.4f}")
print(f"Std: {series.std():.4f}")
print(f"Min: {series.min():.4f}")
print(f"Max: {series.max():.4f}")

# %% [markdown]
# ## 4. Data Preparation
# 
# We need to create sequences of historical data (input) and future values (target).

# %%
def create_sequences(data, seq_length, pred_length):
    """Create input sequences and corresponding targets."""
    X, y = [], []
    
    for i in range(len(data) - seq_length - pred_length):
        # Input: seq_length consecutive values
        X.append(data[i:i + seq_length])
        # Target: next pred_length values
        y.append(data[i + seq_length:i + seq_length + pred_length])
    
    return np.array(X), np.array(y)

# Parameters
SEQ_LENGTH = 96  # Look back 96 time steps (4 days if hourly data)
PRED_LENGTH = 24  # Predict next 24 time steps (next day)
TEST_SPLIT = 0.2  # 20% for testing

# Normalize the data
scaler = MinMaxScaler()
series_scaled = scaler.fit_transform(series.reshape(-1, 1)).flatten()

# Create sequences
X, y = create_sequences(series_scaled, SEQ_LENGTH, PRED_LENGTH)

# Split into train and test
test_size = int(len(X) * TEST_SPLIT)
train_size = len(X) - test_size

X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Convert to PyTorch tensors
X_train_tensor = torch.FloatTensor(X_train).unsqueeze(-1)  # Add feature dimension
y_train_tensor = torch.FloatTensor(y_train).unsqueeze(-1)
X_test_tensor = torch.FloatTensor(X_test).unsqueeze(-1)
y_test_tensor = torch.FloatTensor(y_test).unsqueeze(-1)

print(f"Dataset created successfully!")
print(f"Total sequences: {len(X)}")
print(f"Training sequences: {len(X_train)}")
print(f"Testing sequences: {len(X_test)}")
print(f"Input shape: {X_train_tensor.shape}")
print(f"Target shape: {y_train_tensor.shape}")

# Visualize one sequence
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Show one training example
sample_idx = 0
axes[0].plot(range(SEQ_LENGTH), X_train[sample_idx], label='Input Sequence', marker='o', markersize=3)
axes[0].plot(range(SEQ_LENGTH, SEQ_LENGTH + PRED_LENGTH), y_train[sample_idx], 
             label='Target Values', marker='s', markersize=3, color='red')
axes[0].axvline(x=SEQ_LENGTH - 1, color='green', linestyle='--', label='Prediction Point')
axes[0].set_title(f'Training Example {sample_idx + 1}')
axes[0].set_xlabel('Time Step')
axes[0].set_ylabel('Scaled Value')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Show multiple sequences
for i in range(3):
    axes[1].plot(X_train[i], alpha=0.5, label=f'Sequence {i+1}')
axes[1].set_title('First 3 Training Sequences')
axes[1].set_xlabel('Time Step')
axes[1].set_ylabel('Scaled Value')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Understanding Transformer Architecture
# 
# Let's visualize the key components of a Transformer:

# %%
# Visualize Transformer architecture
fig = plt.figure(figsize=(15, 10))

# Create a simplified Transformer diagram
ax = plt.gca()
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# Components
components = {
    'Input Embedding': (2, 8),
    'Positional Encoding': (2, 7),
    'Encoder Layer': (5, 8),
    'Multi-Head Attention': (5, 7),
    'Feed Forward': (5, 6),
    'Decoder Layer': (8, 8),
    'Output Linear': (8, 5),
    'Softmax': (8, 4)
}

# Draw boxes
for name, (x, y) in components.items():
    ax.add_patch(plt.Rectangle((x-0.8, y-0.3), 1.6, 0.6, 
                               fill=True, color='lightblue', alpha=0.7))
    plt.text(x, y, name, ha='center', va='center', fontsize=9, fontweight='bold')

# Draw arrows
arrows = [
    ((2, 7.7), (4.2, 7.7), 'Input'),
    ((4.8, 7.7), (7.2, 7.7), 'Encoded Features'),
    ((7.8, 7.7), (9, 7.7), 'Output'),
    ((5, 6.7), (5, 7.3), 'Add & Norm'),
    ((5, 5.7), (5, 6.3), 'Add & Norm'),
    ((8, 6.7), (8, 7.3), 'Add & Norm'),
    ((8, 5.7), (8, 6.3), 'Add & Norm'),
    ((8, 4.7), (8, 5.3), 'Probability'),
]

for start, end, label in arrows:
    ax.arrow(start[0], start[1], end[0]-start[0], end[1]-start[1], 
             head_width=0.1, head_length=0.1, fc='black', ec='black', alpha=0.5)
    if label:
        mid_x = (start[0] + end[0]) / 2
        mid_y = (start[1] + end[1]) / 2
        plt.text(mid_x, mid_y + 0.1, label, ha='center', fontsize=8, alpha=0.7)

# Draw Nx notation for multiple layers
plt.text(5, 8.5, 'N×', ha='center', fontsize=12, fontweight='bold', color='red')
plt.text(8, 8.5, 'N×', ha='center', fontsize=12, fontweight='bold', color='red')

plt.title('Simplified Transformer Architecture', fontsize=14, fontweight='bold')
plt.figtext(0.5, 0.01, 
           'Note: For time series forecasting, we typically use only the Encoder part (Encoder-only Transformer)',
           ha='center', fontsize=10, style='italic')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Building a Transformer Model for Time Series
# 
# We'll build an **Encoder-only Transformer** since for forecasting we don't need the decoder (which is used for sequence generation in NLP).

# %%
class PositionalEncoding(nn.Module):
    """Inject some information about the relative or absolute position of tokens in the sequence."""
    
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        # x shape: (seq_len, batch_size, d_model)
        return x + self.pe[:x.size(0), :]

# Let's visualize positional encoding
def visualize_positional_encoding():
    plt.figure(figsize=(12, 6))
    
    d_model = 64
    max_len = 100
    pe = PositionalEncoding(d_model, max_len)
    
    # Get the positional encoding
    pe_matrix = pe.pe.squeeze().numpy()
    
    # Plot
    plt.imshow(pe_matrix, cmap='RdBu', aspect='auto')
    plt.colorbar(label='Positional Encoding Value')
    plt.title(f'Positional Encoding Matrix (Dimensions: {max_len}×{d_model})')
    plt.xlabel('Embedding Dimension')
    plt.ylabel('Position in Sequence')
    plt.tight_layout()
    plt.show()
    
    # Plot a few dimensions
    plt.figure(figsize=(12, 6))
    for i in range(4):
        plt.subplot(2, 2, i+1)
        plt.plot(pe_matrix[:100, i*8], label=f'Dim {i*8}')
        plt.title(f'Positional Encoding - Dimension {i*8}')
        plt.xlabel('Position')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

visualize_positional_encoding()

# %% [markdown]
# ### 6.1 Visualizing Attention Mechanism

# %%
def visualize_attention_patterns():
    """Create visualizations to explain attention mechanism."""
    
    # Create a simple example
    seq_len = 10
    d_model = 4
    
    # Simulate queries, keys, values
    queries = torch.randn(seq_len, d_model)
    keys = torch.randn(seq_len, d_model)
    
    # Compute attention scores
    scores = torch.matmul(queries, keys.T) / math.sqrt(d_model)
    attention_weights = torch.softmax(scores, dim=-1)
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 1. Queries and Keys
    im1 = axes[0].imshow(queries.numpy(), cmap='viridis', aspect='auto')
    axes[0].set_title('Query Matrix')
    axes[0].set_xlabel('Embedding Dimension')
    axes[0].set_ylabel('Position')
    plt.colorbar(im1, ax=axes[0])
    
    # 2. Attention Scores (before softmax)
    im2 = axes[1].imshow(scores.numpy(), cmap='RdBu', aspect='auto')
    axes[1].set_title('Attention Scores\n(before softmax)')
    axes[1].set_xlabel('Key Position')
    axes[1].set_ylabel('Query Position')
    plt.colorbar(im2, ax=axes[1])
    
    # 3. Attention Weights (after softmax)
    im3 = axes[2].imshow(attention_weights.numpy(), cmap='Blues', aspect='auto')
    axes[2].set_title('Attention Weights\n(after softmax)')
    axes[2].set_xlabel('Key Position')
    axes[2].set_ylabel('Query Position')
    plt.colorbar(im3, ax=axes[2])
    
    plt.suptitle('Understanding Attention Mechanism', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    # Explain what's happening
    print("How Attention Works:")
    print("1. Each position generates a Query, Key, and Value")
    print("2. Attention Score = (Query • Keyᵀ) / √d_model")
    print("3. Softmax converts scores to probabilities (weights)")
    print("4. Output = weighted sum of Values using attention weights")
    print("\nIn time series: Positions can attend to important past values!")

visualize_attention_patterns()

# %% [markdown]
# ## 7. Implement the Transformer Model

# %%
class TimeSeriesTransformer(nn.Module):
    """Transformer model for time series forecasting."""
    
    def __init__(self, input_dim=1, d_model=64, nhead=4, num_layers=3, 
                 dim_feedforward=256, dropout=0.1, pred_length=24):
        super(TimeSeriesTransformer, self).__init__()
        
        self.pred_length = pred_length
        
        # 1. Input projection to d_model dimensions
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # 2. Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # 3. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout, # regularization techniques 
            batch_first=True  # Changed to batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 4. Output layers
        self.decoder = nn.Linear(d_model, pred_length)
        
        # 5. Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights with Xavier uniform."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
                
    def forward(self, src, src_mask=None):
        """
        Args:
            src: Input tensor of shape (batch_size, seq_len, input_dim)
        Returns:
            output: Predictions of shape (batch_size, pred_length)
        """
        batch_size, seq_len = src.shape[0], src.shape[1]
        
        # 1. Project input to d_model dimensions
        src = self.input_projection(src)  # (batch_size, seq_len, d_model)
        
        # 2. Add positional encoding
        src = src.permute(1, 0, 2)  # (seq_len, batch_size, d_model) for positional encoding
        src = self.pos_encoder(src)
        src = src.permute(1, 0, 2)  # Back to (batch_size, seq_len, d_model)
        
        # 3. Transformer encoder
        # Create mask if not provided
        if src_mask is None:
            src_mask = self._generate_square_subsequent_mask(seq_len).to(src.device)
        
        encoded = self.transformer_encoder(src, src_mask)
        
        # 4. Use the last position's output for prediction
        last_output = encoded[:, -1, :]  # (batch_size, d_model)
        
        # 5. Decode to prediction length
        output = self.decoder(last_output)  # (batch_size, pred_length)
        
        return output.unsqueeze(-1)  # Add feature dimension back
    
    def _generate_square_subsequent_mask(self, sz):
        """Generate a square mask for the sequence. The masked positions are filled with float('-inf')."""
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

# Create and test the model
model = TimeSeriesTransformer(
    input_dim=1,
    d_model=64,
    nhead=4,
    num_layers=3,
    dim_feedforward=256,
    dropout=0.1,
    pred_length=PRED_LENGTH
)

# Test with a batch
test_batch = X_train_tensor[:4]  # Take first 4 samples
with torch.no_grad():
    output = model(test_batch)
    
print(f"Model created successfully!")
print(f"Input shape: {test_batch.shape}")
print(f"Output shape: {output.shape}")
print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")

# %% [markdown]
# ## 8. Training the Transformer

# %%
# Training parameters
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# Create DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Initialize model, loss, and optimizer
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = TimeSeriesTransformer(
    input_dim=1,
    d_model=64,
    nhead=4,
    num_layers=3,
    dim_feedforward=256,
    dropout=0.1,
    pred_length=PRED_LENGTH
).to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                  patience=10, factor=0.5, verbose=True)

# Training loop
train_losses = []
test_losses = []

print("\nStarting training...")
for epoch in range(EPOCHS):
    # Training phase
    model.train()
    train_loss = 0.0
    
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        predictions = model(batch_x)
        
        # Calculate loss
        loss = criterion(predictions, batch_y)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        train_loss += loss.item()
    
    # Calculate average training loss
    avg_train_loss = train_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    
    # Testing phase
    model.eval()
    test_loss = 0.0
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            test_loss += loss.item()
    
    avg_test_loss = test_loss / len(test_loader)
    test_losses.append(avg_test_loss)
    
    # Update learning rate
    scheduler.step(avg_test_loss)
    
    # Print progress
    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{EPOCHS}], '
              f'Train Loss: {avg_train_loss:.6f}, '
              f'Test Loss: {avg_test_loss:.6f}')

print("Training completed!")

# Plot training history
plt.figure(figsize=(12, 6))
plt.plot(train_losses, label='Training Loss', linewidth=2)
plt.plot(test_losses, label='Validation Loss', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training History')
plt.legend()
plt.grid(True, alpha=0.3)
plt.yscale('log')  # Log scale to better see improvements
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 9. Making Predictions and Visualizing Results

# %%
# Make predictions on test set
model.eval()
all_predictions = []
all_targets = []

with torch.no_grad():
    for batch_x, batch_y in test_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        
        predictions = model(batch_x)
        
        all_predictions.append(predictions.cpu().numpy())
        all_targets.append(batch_y.cpu().numpy())

# Concatenate all predictions and targets
all_predictions = np.concatenate(all_predictions, axis=0)
all_targets = np.concatenate(all_targets, axis=0)

# Reshape to 2D for inverse scaling
all_predictions_2d = all_predictions.reshape(-1, 1)
all_targets_2d = all_targets.reshape(-1, 1)

# Inverse transform to original scale
predictions_original = scaler.inverse_transform(all_predictions_2d)
targets_original = scaler.inverse_transform(all_targets_2d)

# Reshape back
predictions_original = predictions_original.reshape(all_predictions.shape)
targets_original = targets_original.reshape(all_targets.shape)

# Calculate metrics
def calculate_metrics(predictions, targets):
    """Calculate various error metrics."""
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predictions - targets))
    mape = np.mean(np.abs((predictions - targets) / (targets + 1e-8))) * 100
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape
    }

metrics = calculate_metrics(predictions_original, targets_original)

print("\nModel Performance on Test Set:")
for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")

# %% [markdown]
# ## 10. Visualization of Predictions

# %%
# Create comprehensive visualizations
fig = plt.figure(figsize=(20, 15))

# 1. Sample predictions
ax1 = plt.subplot(3, 3, 1)
sample_idx = 0
ax1.plot(range(SEQ_LENGTH), scaler.inverse_transform(X_test[sample_idx].reshape(-1, 1)), 
         label='Input', color='blue', alpha=0.7)
ax1.plot(range(SEQ_LENGTH, SEQ_LENGTH + PRED_LENGTH), targets_original[sample_idx].flatten(),
         label='True Future', color='green', marker='o', markersize=4)
ax1.plot(range(SEQ_LENGTH, SEQ_LENGTH + PRED_LENGTH), predictions_original[sample_idx].flatten(),
         label='Predicted', color='red', marker='s', markersize=4, linestyle='--')
ax1.axvline(x=SEQ_LENGTH - 1, color='black', linestyle='--', alpha=0.5)
ax1.set_title(f'Sample Prediction #{sample_idx + 1}')
ax1.set_xlabel('Time Step')
ax1.set_ylabel('Value')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Multiple predictions
ax2 = plt.subplot(3, 3, 2)
for i in range(3):
    true_vals = targets_original[i].flatten()
    pred_vals = predictions_original[i].flatten()
    ax2.plot(true_vals, label=f'True {i+1}' if i == 0 else None, alpha=0.6)
    ax2.plot(pred_vals, '--', label=f'Pred {i+1}' if i == 0 else None, alpha=0.6)
ax2.set_title('Multiple Predictions')
ax2.set_xlabel('Future Time Steps')
ax2.set_ylabel('Value')
ax2.legend(['True Values', 'Predictions'])
ax2.grid(True, alpha=0.3)

# 3. Scatter plot of predictions vs true values
ax3 = plt.subplot(3, 3, 3)
flat_predictions = predictions_original.flatten()
flat_targets = targets_original.flatten()
ax3.scatter(flat_targets, flat_predictions, alpha=0.5, s=10)
ax3.plot([flat_targets.min(), flat_targets.max()], 
         [flat_targets.min(), flat_targets.max()], 
         'r--', label='Perfect Prediction')
ax3.set_xlabel('True Values')
ax3.set_ylabel('Predicted Values')
ax3.set_title('Predictions vs True Values')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. Error distribution
ax4 = plt.subplot(3, 3, 4)
errors = flat_predictions - flat_targets
ax4.hist(errors, bins=50, edgecolor='black', alpha=0.7)
ax4.axvline(x=0, color='red', linestyle='--', label='Zero Error')
ax4.set_xlabel('Prediction Error')
ax4.set_ylabel('Frequency')
ax4.set_title('Error Distribution')
ax4.legend()
ax4.grid(True, alpha=0.3)

# 5. Metrics visualization
ax5 = plt.subplot(3, 3, 5)
metrics_names = list(metrics.keys())[:-1]  # Exclude MAPE for scaling
metrics_values = [metrics[m] for m in metrics_names]
bars = ax5.bar(metrics_names, metrics_values, alpha=0.7)
ax5.set_ylabel('Error Value')
ax5.set_title('Model Performance Metrics')
ax5.grid(True, alpha=0.3, axis='y')
for bar, value in zip(bars, metrics_values):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
             f'{value:.3f}', ha='center', va='bottom')

# 6. Time series of predictions
ax6 = plt.subplot(3, 3, 6)
# Take first prediction from each sequence
first_predictions = predictions_original[:, 0]
first_targets = targets_original[:, 0]
time_points = np.arange(len(first_predictions))
ax6.plot(time_points, first_targets, label='True', alpha=0.7)
ax6.plot(time_points, first_predictions, label='Predicted', alpha=0.7, linestyle='--')
ax6.set_xlabel('Sample Index')
ax6.set_ylabel('First Future Value')
ax6.set_title('First Future Value Prediction Over Samples')
ax6.legend()
ax6.grid(True, alpha=0.3)

# 7. Residual analysis
ax7 = plt.subplot(3, 3, 7)
residuals = flat_targets - flat_predictions
ax7.scatter(flat_predictions, residuals, alpha=0.5, s=10)
ax7.axhline(y=0, color='red', linestyle='--')
ax7.set_xlabel('Predicted Values')
ax7.set_ylabel('Residuals (True - Predicted)')
ax7.set_title('Residual Plot')
ax7.grid(True, alpha=0.3)

# 8. Learning curve zoom
ax8 = plt.subplot(3, 3, 8)
ax8.plot(train_losses[10:], label='Training Loss', linewidth=2)
ax8.plot(test_losses[10:], label='Validation Loss', linewidth=2)
ax8.set_xlabel('Epoch (from 10)')
ax8.set_ylabel('MSE Loss')
ax8.set_title('Learning Curves (Zoomed)')
ax8.legend()
ax8.grid(True, alpha=0.3)
ax8.set_yscale('log')

# 9. Cumulative prediction error
ax9 = plt.subplot(3, 3, 9)
cumulative_error = np.cumsum(np.abs(flat_targets - flat_predictions))
ax9.plot(cumulative_error)
ax9.set_xlabel('Number of Predictions')
ax9.set_ylabel('Cumulative Absolute Error')
ax9.set_title('Cumulative Prediction Error')
ax9.grid(True, alpha=0.3)

plt.suptitle('Transformer Time Series Forecasting - Comprehensive Analysis', 
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 11. Understanding What the Model Learned
