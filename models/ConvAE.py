import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.pytorch_utils import PyTorchUtils


class ConvAutoencoder(nn.Module):
    def __init__(self, n_features, cfg):
        super().__init__()
        hidden = cfg["hidden_channels"]
        latent = cfg["latent_channels"]
        kernel = cfg["kernel_size"]
        padding = kernel // 2

        self.encoder_conv1 = nn.Conv1d(n_features, hidden, kernel, padding=padding)
        self.encoder_conv2 = nn.Conv1d(hidden, latent, kernel, padding=padding)
        self.pool = nn.MaxPool1d(2)

        self.decoder_conv1 = nn.Conv1d(latent, hidden, kernel, padding=padding)
        self.decoder_conv2 = nn.Conv1d(hidden, n_features, kernel, padding=padding)

    def forward(self, x):
        x1 = F.relu(self.encoder_conv1(x))
        x2 = self.pool(x1)

        z = F.relu(self.encoder_conv2(x2))
        z = self.pool(z)

        z = F.interpolate(z, size=x2.shape[-1], mode="linear", align_corners=False)
        z = F.relu(self.decoder_conv1(z))
        z = F.interpolate(z, size=x.shape[-1], mode="linear", align_corners=False)

        out = self.decoder_conv2(z)

        return out

class ConvAE(PyTorchUtils):
    def __init__(self, cfg):
        super().__init__(seed=cfg["seed"], device=cfg["device"])
        self.cfg = cfg
        self.seq_len = cfg["seq_len"]
        self.epochs = cfg["epochs"]
        self.batch_size = cfg["batch_size"]
        self.lr = cfg["lr"]
        self.weight_decay = cfg["weight_decay"]
        self.grad_clip = cfg["grad_clip"]
        self.model_name = "ConvAE"

    def _reshape(self, X):
        X = np.asarray(X, dtype=np.float32)
        return X.reshape(len(X), -1, self.seq_len)

    def _fit_scaler(self, X):
        self.mu_ = X.mean(axis=(0, 2))
        self.sigma_ = X.std(axis=(0, 2))

        self.sigma_[self.sigma_ < 1e-6] = 1.0

    def _prepare_input(self, x):
        x = self._reshape(x)
        x = (x - self.mu_[None, :, None]) / self.sigma_[None, :, None]

        return self.to_tensor(x)

    def fit(self, x, y=None):
        self.set_seed()
        x = np.asarray(x)
        train_idx, val_idx = self._train_val_split(len(x))

        self._fit_scaler(self._reshape(x[train_idx]))
        x_train = self._prepare_input(x[train_idx])
        x_val = self._prepare_input(x[val_idx]) if val_idx is not None else None

        self.net_ = self.to_device(ConvAutoencoder(x_train.shape[1], self.cfg))
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loader = torch.utils.data.DataLoader(x_train, batch_size=self.batch_size, shuffle=True)

        self._fit_loop(lambda epoch: self._train_epoch(loader, opt),
                       (lambda: self._score(x_val).mean()) if x_val is not None else None)
        self.decision_scores_ = self._score(self._prepare_input(x))

        return self

    def _train_epoch(self, loader, opt):
        self.net_.train()
        total, n = 0.0, 0

        for batch in loader:
            batch = self.to_device(batch)
            opt.zero_grad()
            loss = self._reconstruction_error(batch).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net_.parameters(), self.grad_clip)
            opt.step()
            total += loss.item() * len(batch)
            n += len(batch)

        return total / n

    def _reconstruction_error(self, batch):
        """ MSE: [B, F, T] --> [B, ]
         
        change to dim=1 by aggregation """
        reconstruction = self.net_(batch)
        return ((reconstruction - batch) ** 2).mean(dim=(1, 2))

    @torch.no_grad()
    def _score(self, x):
        self.net_.eval()
        loader = torch.utils.data.DataLoader(x, batch_size=self.batch_size)
        scores = []

        for batch in loader:
            batch = self.to_device(batch)
            scores.append(self._reconstruction_error(batch).cpu().numpy())

        return np.concatenate(scores)

    def decision_function(self, X):
        X = self._prepare_input(X)
        return self._score(X)

        
        
        
