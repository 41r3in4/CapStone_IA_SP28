"""PyTorch Binary MLP baseline with latent encoder encode(X) and CSR mini-batch support."""
import numpy as np
from scipy import sparse
import torch
from torch import nn


def _batch_to_tensor(X_batch, device):
    if sparse.issparse(X_batch):
        arr = X_batch.toarray().astype(np.float32, copy=False)
    else:
        arr = np.asarray(X_batch, dtype=np.float32)
    return torch.from_numpy(arr).to(device)


class _MLPNet(nn.Module):
    def __init__(self, input_dim, hidden_dims=(256, 64), dropout=0.2):
        super().__init__()
        layers = []
        prev_dim = int(input_dim)
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, int(h_dim)))
            layers.append(nn.ReLU())
            if dropout and dropout > 0.0:
                layers.append(nn.Dropout(float(dropout)))
            prev_dim = int(h_dim)
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Linear(prev_dim, 1)

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.head(self.encode(x)).squeeze(-1)


class MLPModel:
    """PyTorch MLP baseline: Input(d) -> 256 -> 64 -> 1 with ReLU, Dropout, Adam & BCE.

    Supports both dense NumPy arrays and SciPy CSR sparse matrices (converting only
    mini-batches to dense tensors) so it scales cleanly to high-dimensional Drebin data.
    """

    def __init__(
        self,
        input_dim,
        hidden_dims=(256, 64),
        dropout=0.2,
        class_weight="balanced",
        lr=1e-3,
        weight_decay=1e-4,
        epochs=20,
        batch_size=64,
        seed=42,
        device=None,
    ):
        self.input_dim = int(input_dim)
        if isinstance(hidden_dims, int):
            hidden_dims = (hidden_dims,)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.dropout = float(dropout)
        self.class_weight = class_weight
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.net = _MLPNet(self.input_dim, self.hidden_dims, self.dropout).to(self.device)
        self.loss_history_ = []

    def fit(self, X, y, epochs=None, lr=None, batch_size=None, seed=None):
        """Train MLP with Adam and class-weighted Binary Cross-Entropy (BCEWithLogitsLoss)."""
        epochs = self.epochs if epochs is None else int(epochs)
        lr = self.lr if lr is None else float(lr)
        batch_size = self.batch_size if batch_size is None else int(batch_size)
        run_seed = self.seed if seed is None else int(seed)

        y_arr = np.asarray(y, dtype=np.float32)
        n = len(y_arr)
        rng = np.random.default_rng(run_seed)
        torch.manual_seed(run_seed)

        pos_weight = None
        if self.class_weight == "balanced":
            n_pos = float(np.sum(y_arr == 1.0))
            n_neg = float(np.sum(y_arr == 0.0))
            if n_pos > 0.0 and n_neg > 0.0:
                pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=self.device)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=self.weight_decay)

        self.net.train()
        history = []
        for _ in range(epochs):
            perm = rng.permutation(n)
            epoch_losses = []
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = _batch_to_tensor(X[idx], self.device)
                yb = torch.from_numpy(y_arr[idx]).to(self.device)

                optimizer.zero_grad()
                logits = self.net(xb)
                loss = criterion(logits, yb)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss during MLP training")
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=5.0)
                optimizer.step()
                epoch_losses.append(float(loss.item()))
            history.append(float(np.mean(epoch_losses)))

        self.loss_history_ = history
        return self

    @torch.no_grad()
    def encode(self, X, batch_size=256):
        """Extract penultimate latent representations for drift detection / contrastive learning."""
        self.net.eval()
        n = X.shape[0]
        chunks = []
        for start in range(0, n, batch_size):
            xb = _batch_to_tensor(X[start : start + batch_size], self.device)
            z = self.net.encode(xb).cpu().numpy()
            chunks.append(z)
        return np.vstack(chunks) if chunks else np.empty((0, self.hidden_dims[-1]), dtype=np.float32)

    @torch.no_grad()
    def predict_proba(self, X, batch_size=256):
        """Return predicted malware probability in [0, 1]."""
        self.net.eval()
        n = X.shape[0]
        chunks = []
        for start in range(0, n, batch_size):
            xb = _batch_to_tensor(X[start : start + batch_size], self.device)
            probs = torch.sigmoid(self.net(xb)).cpu().numpy()
            chunks.append(probs)
        return np.concatenate(chunks).astype(np.float64) if chunks else np.empty(0, dtype=np.float64)

    def score_samples(self, X):
        """Unified scoring interface for experiment runner."""
        return self.predict_proba(X)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
