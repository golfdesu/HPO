import os
import sys
import gc
import json
import math
import time
import subprocess
import warnings
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

try:
    import optuna
except ImportError:
    print("Installing Optuna...")
    os.system("pip install optuna")
    import optuna

warnings.filterwarnings('ignore')

# Reproducibility
import random
SEED = 42

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if 'torch' in sys.modules:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(SEED)

# CPU Multithreading Speed Optimization
num_cpus = os.cpu_count() or 4
torch.set_num_threads(min(16, num_cpus))
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if __name__ == '__main__':
    print("PyTorch Version:", torch.__version__)
    print("Using Device:", device)
    if device.type == 'cuda':
        print("GPU Model:", torch.cuda.get_device_name(0))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    else:
        print(f"CPU Multithreading Optimized with {num_cpus} threads")

# ==============================================================================
# 1. Dataset Loading & Preprocessing (Paper Invariants: Caltech with Weather)
# ==============================================================================
dataset_target = os.environ.get('DATASET_TARGET', 'acn_jpl_ready_v3')
if 'caltech' in dataset_target.lower():
    csv_candidates = [
        '../data_cleaned/acn_caltech_ready_v3.csv',
        'data_cleaned/acn_caltech_ready_v3.csv',
        '../../data_cleaned/acn_caltech_ready_v3.csv',
        'acn_caltech_ready_v3.csv',
        '../data_cleaned/acn_caltech_ready2.csv',
        'data_cleaned/acn_caltech_ready2.csv'
    ]
    dataset_name_tag = 'acn_caltech_v3'
else:
    csv_candidates = [
        '../data_cleaned/acn_jpl_ready_v3.csv',
        'data_cleaned/acn_jpl_ready_v3.csv',
        '../data_cleaned/acn_jpn_ready_v3.csv',
        'data_cleaned/acn_jpn_ready_v3.csv',
        '../../data_cleaned/acn_jpl_ready_v3.csv',
        '../../data_cleaned/acn_jpn_ready_v3.csv',
        'acn_jpl_ready_v3.csv',
        'acn_jpn_ready_v3.csv'
    ]
    dataset_name_tag = 'acn_jpl'

data_path = None
for cand in csv_candidates:
    if os.path.exists(cand):
        data_path = cand
        break

if data_path is None:
    raise FileNotFoundError(f"Could not locate dataset for target {dataset_target}")

print(f"Loading dataset from: {data_path} (Target: {dataset_name_tag})")

df = pd.read_csv(data_path)
df['connectionTime'] = pd.to_datetime(df['connectionTime'])
df = df.set_index('connectionTime')
df = df.sort_index()  # Enforce chronological order before time-based split
df = df.drop(columns=['prcp', 'tempDiff_48', 'cldc'], errors='ignore')

cols = [c for c in df.columns if c != 'kWhDelivered']
for col in df.columns:
    df[col] = df[col].astype('float32')

X = df[cols]
y = df['kWhDelivered']

# Train/Val Split (60% Train, 20% Val; Test split untouched during HPO)
train_len = int(len(df) * 0.6)
val_len   = int(len(df) * 0.2)

X_train = X[:train_len]
X_val   = X[train_len : train_len + val_len]

y_train = y[:train_len]
y_val   = y[train_len : train_len + val_len]

scaler_X = MinMaxScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_val_scaled   = scaler_X.transform(X_val)

scaler_y = MinMaxScaler()
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
y_val_scaled   = scaler_y.transform(y_val.values.reshape(-1, 1)).flatten()

# Inverted Transformer Tokenization: Target appended as final variate token
TARGET_CH_IDX = X_train_scaled.shape[1]
X_train_scaled = np.concatenate([X_train_scaled, y_train_scaled.reshape(-1, 1)], axis=1)
X_val_scaled   = np.concatenate([X_val_scaled,   y_val_scaled.reshape(-1, 1)], axis=1)
NUM_VARIATES   = X_train_scaled.shape[1]

# EEO Subspace Partitions
exo_col_names = ['temp', 'rhum', 'wspd', 'pres', 'apparent_temp', 'tempMean_48']
exo_indices = [i for i, c in enumerate(cols) if c in exo_col_names]
endo_indices = [i for i, c in enumerate(cols) if c not in exo_col_names] + [TARGET_CH_IDX]

# Peak Load Threshold in MinMax-scaled space (strictly from TRAIN — zero leakage)
peak_threshold_scaled = float(np.percentile(y_train_scaled, 80))

LOOKBACK = 96
HORIZON  = 48

def create_windowed_tensors(X_data, y_data, lookback, horizon):
    X_win = np.lib.stride_tricks.sliding_window_view(X_data[:-horizon], window_shape=lookback, axis=0).transpose(0, 2, 1)
    y_win = np.lib.stride_tricks.sliding_window_view(y_data[lookback:], window_shape=horizon, axis=0)
    X_t = torch.from_numpy(np.ascontiguousarray(X_win, dtype=np.float32))
    y_t = torch.from_numpy(np.ascontiguousarray(y_win, dtype=np.float32))
    return X_t, y_t

print("Pre-building sequence tensors & pre-loading to compute device...")
X_train_t, y_train_t = create_windowed_tensors(X_train_scaled, y_train_scaled, LOOKBACK, HORIZON)
X_val_t,   y_val_t   = create_windowed_tensors(X_val_scaled,   y_val_scaled,   LOOKBACK, HORIZON)

X_train_dev = X_train_t.to(device)
y_train_dev = y_train_t.to(device)
X_val_dev   = X_val_t.to(device)
y_val_dev   = y_val_t.to(device)
n_train = X_train_dev.size(0)
n_val   = X_val_dev.size(0)

print(f"Dataset Loaded: {data_path} | Train Sequences: {n_train}, Val Sequences: {n_val} (Device: {device})")
print(f"Variates: {NUM_VARIATES} (Endogenous: {len(endo_indices)}, Exogenous: {len(exo_indices)})")

# ==============================================================================
# 2. Architectural Components (Inverted Custom Transformer v9 Engine)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


class FastMHA(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout_p = dropout

    def forward(self, query, key, value, is_causal=False):
        B, Sq, _ = query.shape
        _, Sk, _ = key.shape

        q = self.q_proj(query).view(B, Sq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, Sk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, Sk, self.num_heads, self.head_dim).transpose(1, 2)

        drop_p = self.dropout_p if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).reshape(B, Sq, self.embed_dim)
        return self.out_proj(attn_out)


class MultiScaleTemporalFrontEnd(nn.Module):
    def __init__(self, kernels=(3, 11, 25), init_scale=0.1):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(1, 1, kernel_size=k, padding=k // 2)
            for k in kernels
        ])
        self.fuse = nn.Linear(len(kernels), 1)
        self.res_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x_var):
        B, N, L = x_var.shape
        x_flat = x_var.reshape(B * N, 1, L)
        ms = torch.stack([conv(x_flat).squeeze(1) for conv in self.convs], dim=-1)
        delta = F.gelu(self.fuse(ms)).squeeze(-1).reshape(B, N, L)
        return x_var + self.res_scale * delta


class AdaptiveGatedReadoutHead(nn.Module):
    def __init__(self, d_model, horizon, dropout_rate=0.1, non_negative=True, softplus_beta=10.0):
        super().__init__()
        self.non_negative = non_negative
        self.softplus_beta = float(softplus_beta)
        self.direct_proj = nn.Linear(d_model, horizon)
        self.context_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, horizon)
        )
        self.gate_proj = nn.Linear(d_model, horizon)
        nn.init.constant_(self.gate_proj.bias, -2.0)
        nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.01)

    def forward(self, target_token, global_context):
        direct_out = self.direct_proj(target_token)
        context_out = self.context_mlp(global_context)
        gate = torch.sigmoid(self.gate_proj(target_token))
        raw_out = direct_out + gate * context_out
        if self.non_negative:
            return F.softplus(raw_out, beta=self.softplus_beta)
        return raw_out


class InvertedCustomTransformer(nn.Module):
    def __init__(self, lookback, num_variates, horizon, target_ch_idx,
                 d_model=64, num_heads=4, d_ff=256, num_layers=2, dropout_rate=0.1,
                 endo_indices=None, exo_indices=None,
                 use_multiscale_frontend=True, non_negative=True, softplus_beta=10.0):
        super().__init__()
        self.lookback = lookback
        self.num_variates = num_variates
        self.horizon = horizon
        self.target_ch_idx = target_ch_idx
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_layers = num_layers
        self.endo_indices = endo_indices
        self.exo_indices = exo_indices
        self.use_multiscale_frontend = bool(use_multiscale_frontend)

        if self.use_multiscale_frontend:
            self.ms_frontend = MultiScaleTemporalFrontEnd(kernels=(3, 11, 25), init_scale=0.1)

        # Disentangled EEO Variate Projections (guarded for no-weather datasets)
        if endo_indices is not None and exo_indices is not None and len(exo_indices) > 0:
            self.use_disentangled_proj = True
            self.endo_proj = nn.Linear(lookback, d_model)
            self.exo_proj  = nn.Linear(lookback, d_model)
            self.register_buffer("endo_idx_buf", torch.as_tensor(endo_indices, dtype=torch.long))
            self.register_buffer("exo_idx_buf", torch.as_tensor(exo_indices, dtype=torch.long))
        else:
            self.use_disentangled_proj = False
            self.variate_proj = nn.Linear(lookback, d_model)

        self.register_buffer("eye_d_model", torch.eye(d_model).unsqueeze(0))
        self.register_buffer("eye_num_heads", torch.eye(num_heads).unsqueeze(0))

        self.drop_in = nn.Dropout(dropout_rate)

        # Cross-Variate Attention Layers (Pre-LN RMSNorm)
        self.enc_attn = nn.ModuleList([
            FastMHA(embed_dim=d_model, num_heads=num_heads, dropout=dropout_rate)
            for _ in range(num_layers)
        ])
        self.enc_norm1 = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])
        self.enc_ffn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(d_ff, d_model)
            ) for _ in range(num_layers)
        ])
        self.enc_norm2 = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])
        self.enc_final_norm = RMSNorm(d_model)
        self.drop_enc = nn.Dropout(dropout_rate)

        # Adaptive Gated Residual Non-Negative Readout Head (v8/v9)
        self.out_head = AdaptiveGatedReadoutHead(
            d_model, horizon, dropout_rate=dropout_rate,
            non_negative=non_negative, softplus_beta=softplus_beta
        )
        self.all_attn_layers = list(self.enc_attn)

    def forward(self, x):
        B = x.size(0)
        x_inv = x.transpose(1, 2)  # [batch, num_variates, lookback]

        if self.use_disentangled_proj:
            tokens = torch.empty(B, self.num_variates, self.d_model, device=x.device, dtype=x.dtype)
            x_endo = x_inv[:, self.endo_idx_buf, :]
            if self.use_multiscale_frontend:
                x_endo = self.ms_frontend(x_endo)
            tokens[:, self.endo_idx_buf, :] = self.endo_proj(x_endo)
            tokens[:, self.exo_idx_buf, :]  = self.exo_proj(x_inv[:, self.exo_idx_buf, :])
        else:
            x_var = self.ms_frontend(x_inv) if self.use_multiscale_frontend else x_inv
            tokens = self.variate_proj(x_var)

        tokens = self.drop_in(tokens)

        for i in range(self.num_layers):
            normed = self.enc_norm1[i](tokens)
            attn_out = self.enc_attn[i](normed, normed, normed, is_causal=False)
            tokens = tokens + self.drop_enc(attn_out)

            normed = self.enc_norm2[i](tokens)
            ffn_out = self.enc_ffn[i](normed)
            tokens = tokens + self.drop_enc(ffn_out)

        tokens = self.enc_final_norm(tokens)

        target_token = tokens[:, self.target_ch_idx, :]
        global_mean  = torch.mean(tokens, dim=1)
        out = self.out_head(target_token, global_mean)
        return out

    def compute_vectorized_orthogonal_penalty(self, strength=1e-5, inter_head_strength=1e-5, eeo_strength=1e-5):
        if strength <= 0.0 and inter_head_strength <= 0.0 and eeo_strength <= 0.0:
            return torch.zeros((), device=self.eye_d_model.device)

        q_weights = [layer.q_proj.weight for layer in self.all_attn_layers]
        k_weights = [layer.k_proj.weight for layer in self.all_attn_layers]
        v_weights = [layer.v_proj.weight for layer in self.all_attn_layers]
        out_weights = [layer.out_proj.weight for layer in self.all_attn_layers]

        stacked_qk = torch.stack(q_weights + k_weights, dim=0)
        stacked_v_out = torch.stack(v_weights + out_weights, dim=0)
        all_weights = torch.cat([stacked_qk, stacked_v_out], dim=0)

        penalty = torch.zeros((), device=all_weights.device)

        # 1. Intra-Matrix Isometry
        if strength > 0.0:
            wt_w = torch.bmm(all_weights.transpose(1, 2), all_weights)
            penalty = penalty + strength * torch.sum((wt_w - self.eye_d_model) ** 2)

        # 2. Inter-Head Diversity
        num_qk = stacked_qk.size(0)
        if inter_head_strength > 0.0 and self.num_heads > 1:
            w_heads_flat = stacked_qk.view(num_qk, self.num_heads, -1)
            head_norms = torch.norm(w_heads_flat, dim=-1, keepdim=True) + 1e-8
            norm_gram = torch.bmm(w_heads_flat, w_heads_flat.transpose(1, 2)) / (head_norms * head_norms.transpose(1, 2))
            off_diag = norm_gram - self.eye_num_heads
            inter_loss = torch.sum(off_diag ** 2) / (self.num_heads * (self.num_heads - 1))
            penalty = penalty + inter_head_strength * inter_loss

        # 3. EEO Cross-Subspace Orthogonality
        if eeo_strength > 0.0 and self.use_disentangled_proj:
            w_endo = F.normalize(self.endo_proj.weight, p=2, dim=-1)
            w_exo  = F.normalize(self.exo_proj.weight, p=2, dim=-1)
            cross_cos = torch.mm(w_endo, w_exo.t())
            eeo_loss = torch.sum(cross_cos ** 2) / (self.d_model * self.d_model)
            penalty = penalty + eeo_strength * eeo_loss

        return penalty


def make_adam_optimizer(params, lr, weight_decay, dev):
    if dev.type == 'cuda':
        try:
            return optim.Adam(params, lr=lr, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
    return optim.Adam(params, lr=lr, weight_decay=weight_decay)


def compute_peak_aware_composite_loss(pred, target, alpha=0.5, beta=0.05,
                                      peak_threshold_scaled=None, peak_weight=0.25, under_asym=0.25):
    base = alpha * (pred - target) ** 2 + (1.0 - alpha) * F.smooth_l1_loss(pred, target, beta=beta, reduction='none')
    if peak_threshold_scaled is not None and peak_weight > 0.0:
        is_peak = (target >= peak_threshold_scaled).float()
        is_under = (pred < target).float()
        w = 1.0 + peak_weight * is_peak * (1.0 + under_asym * is_under)
        return (w * base).mean()
    return base.mean()


def get_orthogonal_reg_multiplier(epoch, max_epochs, warmup_ratio=0.25, min_ratio=0.1):
    warmup_epochs = int(max_epochs * warmup_ratio)
    if epoch <= warmup_epochs:
        return 1.0
    progress = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine_decay


# ==============================================================================
# 3. Full Search Optuna Objective Function (Model 00 v9)
# ==============================================================================
def objective(trial):
    # Architecture Search (Locked for capacity parity across benchmarks)
    d_model      = trial.suggest_categorical('d_model', [128])
    num_heads    = trial.suggest_categorical('num_heads', [8])
    d_ff_mult    = trial.suggest_categorical('d_ff_mult', [4])
    d_ff         = d_model * d_ff_mult
    num_layers   = trial.suggest_categorical('num_layers', [2])
    dropout_rate = trial.suggest_float('dropout_rate', 0.05, 0.25, step=0.05)

    # Optimization Hyperparameters
    learning_rate = trial.suggest_float('learning_rate', 1e-4, 3e-3, log=True)
    weight_decay  = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    batch_size    = trial.suggest_categorical('batch_size', [32])

    # Orthogonal Regularization Weights (Thesis Custom Mechanisms)
    attn_orthogonal_reg       = trial.suggest_float('attn_orthogonal_reg', 1e-6, 1e-2, log=True)
    inter_head_orthogonal_reg = trial.suggest_float('inter_head_orthogonal_reg', 1e-6, 1e-3, log=True)
    eeo_orthogonal_reg        = trial.suggest_float('eeo_orthogonal_reg', 1e-6, 1e-3, log=True)

    # v9 Loss & Physics Head Hyperparameters
    loss_alpha    = trial.suggest_float('loss_alpha', 0.35, 0.70, step=0.05)
    peak_weight   = trial.suggest_float('peak_weight', 0.0, 0.5, step=0.05)
    under_asym    = trial.suggest_float('under_asym', 0.0, 0.4, step=0.1)
    softplus_beta = trial.suggest_categorical('softplus_beta', [5.0, 10.0, 15.0, 20.0])

    model = InvertedCustomTransformer(
        lookback=LOOKBACK,
        num_variates=NUM_VARIATES,
        horizon=HORIZON,
        target_ch_idx=TARGET_CH_IDX,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        num_layers=num_layers,
        dropout_rate=dropout_rate,
        endo_indices=endo_indices,
        exo_indices=exo_indices,
        use_multiscale_frontend=True,
        non_negative=True,
        softplus_beta=softplus_beta
    ).to(device)

    optimizer = make_adam_optimizer(model.parameters(), lr=learning_rate, weight_decay=weight_decay, dev=device)

    epochs = 30
    patience = 10
    patience_counter = 0
    best_val_loss = float('inf')
    n_batches_train = n_train // batch_size
    eval_batch_size = 1024

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        reg_mult = get_orthogonal_reg_multiplier(epoch, epochs, warmup_ratio=0.25, min_ratio=0.1)
        for b_i in range(n_batches_train):
            idx = perm[b_i * batch_size : (b_i + 1) * batch_size]
            b_X = X_train_dev[idx]
            b_y = y_train_dev[idx]

            optimizer.zero_grad(set_to_none=True)
            out = model(b_X)
            forecast_loss = compute_peak_aware_composite_loss(
                out, b_y,
                alpha=loss_alpha,
                beta=0.05,
                peak_threshold_scaled=peak_threshold_scaled,
                peak_weight=peak_weight,
                under_asym=under_asym
            )
            ortho_loss = model.compute_vectorized_orthogonal_penalty(
                strength=attn_orthogonal_reg * reg_mult,
                inter_head_strength=inter_head_orthogonal_reg * reg_mult,
                eeo_strength=eeo_orthogonal_reg * reg_mult
            )
            loss = forecast_loss + ortho_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Fixed unweighted validation objective for fair trial comparison & pruning
        model.eval()
        val_loss_acc = torch.zeros((), device=device)
        with torch.inference_mode():
            for v_i in range(0, n_val, eval_batch_size):
                b_X = X_val_dev[v_i : v_i + eval_batch_size]
                b_y = y_val_dev[v_i : v_i + eval_batch_size]
                v_loss = compute_peak_aware_composite_loss(
                    model(b_X), b_y,
                    alpha=0.5,
                    beta=0.05,
                    peak_threshold_scaled=None,
                    peak_weight=0.0
                )
                val_loss_acc += v_loss.detach() * b_X.size(0)
        val_loss = float(val_loss_acc.item() / n_val)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

        trial.report(val_loss, step=epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return best_val_loss


# ==============================================================================
# 4. Main Optuna Execution Loop
# ==============================================================================
if __name__ == '__main__':
    print("=" * 65)
    print(f"🚀 Model 00 v9 Inverted Custom Transformer FULL HPO ({dataset_name_tag})")
    print("=" * 65)
    print(f"Dataset   : {data_path} (Target: {dataset_name_tag})")
    print("Trials    : 50 Trials (Full Search Space on 100% Chronological Splits)")
    print("Pruner    : MedianPruner (Startup=10, Warmup=10)\n")
    optuna.logging.set_verbosity(optuna.logging.INFO)

    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=10),
        direction="minimize",
        study_name=f"00_hpo_tfm_custom_pytorch_v9_{dataset_name_tag}"
    )

    study.optimize(objective, n_trials=50)

    print("\n" + "=" * 65)
    print("🏆 BEST HYPERPARAMETERS FOUND (FULL SEARCH):")
    print("=" * 65)
    for key, val in study.best_params.items():
        print(f"  - {key:<30}: {val}")
    print(f"\n  - Lowest Validation Loss: {study.best_value:.6f}")
    print("=" * 65)

    # Save best parameters strictly to root (.) per HPC invariant
    output_json = "00_hpo_tfm_custom_pytorch_best_params.json"
    output_json_dataset = f"00_hpo_tfm_custom_pytorch_best_params_{dataset_name_tag}.json"
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    completed_trials.sort(key=lambda t: t.value)
    top_10 = [
        {
            "rank": rank + 1,
            "trial_number": t.number,
            "val_loss": float(t.value),
            "params": t.params
        }
        for rank, t in enumerate(completed_trials[:10])
    ]

    best_data = {
        "model_name": "00_hpo_tfm_custom_pytorch",
        "version": "v9_multiscale_nonneg_peak",
        "search_mode": "FULL_100_PERCENT",
        "dataset": dataset_name_tag,
        "architecture_paradigm": "inverted_variate_centric_transformer",
        "base_model": "07_hpo_itfm_pytorch",
        "best_val_loss": float(study.best_value),
        "best_params": study.best_params,
        "top_10_trials": top_10
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(best_data, f, indent=4)
    with open(output_json_dataset, "w", encoding="utf-8") as f:
        json.dump(best_data, f, indent=4)
    print(f"\nSaved best parameters strictly to root: {output_json} & {output_json_dataset}")
