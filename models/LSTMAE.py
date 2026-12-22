import numpy as np
import torch
import torch.nn as nn

from models.pytorch_utils import PyTorchUtils


class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features, cfg):
        super().__init__()
        hidden, latent, num_layers = cfg["hidden_size"], cfg["latent"], cfg["num_layers"]
        dropout = cfg["dropout"] if num_layers > 1 else 0.0

        self.encoder = nn.LSTM(n_features, hidden, num_layers, batch_first=True, dropout=dropout)
        self.to_latent = nn.Linear(hidden, latent)
        self.decoder = nn.LSTM(latent, hidden, num_layers, batch_first=True, dropout=dropout)
        self.output = nn.Linear(hidden, n_features)

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        z = self.to_latent(h[-1])
        z_seq = z.unsqueeze(1).repeat(1, x.shape[1], 1)
        out, _ = self.decoder(z_seq)
        return self.output(out)
   

class LSTMAE(PyTorchUtils):
    def __init__(self, cfg):
        super().__init__(seed=cfg["seed"], device=cfg["device"])
        self.cfg = cfg
        self.seq_len = cfg["seq_len"]
        self.epochs = cfg["epochs"]
        self.batch_size = cfg["batch_size"]
        self.lr = cfg["lr"]
        self.weight_decay = cfg["weight_decay"]
        self.grad_clip = cfg["grad_clip"]
        self.model_name = 'LSTMAE'

    def _reshape(self, x):
        """ [N, F*T] --> [N, F, T] """
        x = np.asarray(x, dtype=np.float32)
        return x.reshape(len(x), -1, self.seq_len)

    def _fit_scaler(self, x):
        self.mu_ = x.mean(axis=(0, 2))
        self.sigma_ = x.std(axis=(0, 2))
        self.sigma_[self.sigma_ < 1e-6] = 1.0

    def _prepare_input(self, x):
        """ [N, F*T] --> [N, T, F] """
        x = self._reshape(x).transpose(0, 2, 1)
        x = (x - self.mu_) / self.sigma_
        return self.to_tensor(x)

    def fit(self, x, y=None):
        self.set_seed()
        x = np.asarray(x)
        train_idx, val_idx = self._train_val_split(len(x))

        self._fit_scaler(self._reshape(x[train_idx]))
        x_train = self._prepare_input(x[train_idx])
        x_val = self._prepare_input(x[val_idx]) if val_idx is not None else None

        self.net_ = self.to_device(LSTMAutoencoder(x_train.shape[2], self.cfg))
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
        """ MSE: [B, T, F] --> [B, ] """
        return ((self.net_(batch) - batch) ** 2).mean(dim=(1, 2))

    @torch.no_grad()
    def _score(self, x):
        self.net_.eval()
        loader = torch.utils.data.DataLoader(x, batch_size=self.batch_size)
        return np.concatenate([self._reconstruction_error(self.to_device(b)).cpu().numpy() for b in loader])

    def decision_function(self, X):
        return self._score(self._prepare_input(X))
