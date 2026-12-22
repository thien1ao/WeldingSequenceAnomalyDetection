import numpy as np
import torch
import torch.nn as nn

from models.pytorch_utils import PyTorchUtils


class USAutoencoder(nn.Module):
    def __init__(self, input_dim, cfg):
        super().__init__()
        hidden, latent = cfg["hidden_size"], cfg["latent"]

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, latent), nn.ReLU(),
        )
        self.decoder1 = nn.Sequential(
            nn.Linear(latent, hidden), nn.ReLU(),
            nn.Linear(hidden, input_dim), nn.Sigmoid(),
        )
        self.decoder2 = nn.Sequential(
            nn.Linear(latent, hidden), nn.ReLU(),
            nn.Linear(hidden, input_dim), nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        ae1 = self.decoder1(z)
        ae2 = self.decoder2(z)
        ae2_ae1 = self.decoder2(self.encoder(ae1))
        return ae1, ae2, ae2_ae1


class USAD(PyTorchUtils):
    def __init__(self, cfg):
        super().__init__(seed=cfg["seed"], device=cfg["device"])
        self.cfg = cfg
        self.seq_len = cfg["seq_len"]
        self.window_size = cfg["window_size"]
        self.stride = cfg["stride"]
        self.aggregate = cfg["aggregate"]
        self.alpha = cfg["alpha"]
        self.beta = cfg["beta"]
        self.epochs = cfg["epochs"]
        self.batch_size = cfg["batch_size"]
        self.lr = cfg["lr"]
        self.weight_decay = cfg["weight_decay"]
        self.grad_clip = cfg["grad_clip"]
        self.model_name = "USAD"

    @staticmethod
    def mse(a, b):
        return ((a - b) ** 2).mean()

    def _reshape(self, X):
        X = np.asarray(X, dtype=np.float32)
        return X.reshape(len(X), -1, self.seq_len)

    def _fit_scaler(self, X):
        self.min_ = X.min(axis=(0, 2))
        self.range_ = X.max(axis=(0, 2)) - self.min_
        self.range_[self.range_ < 1e-6] = 1.0

    def _window_starts(self, T):
        starts = list(range(0, T - self.window_size + 1, self.stride))
        if starts[-1] != T - self.window_size:
            starts.append(T - self.window_size)
        return np.array(starts)

    def _prepare_input(self, X):
        X = self._reshape(X)
        X = (X - self.min_[None, :, None]) / self.range_[None, :, None]
        X = X.transpose(0, 2, 1)

        idx = self._window_starts(X.shape[1])[:, None] + np.arange(self.window_size)
        windows = X[:, idx, :]
        return self.to_tensor(windows.reshape(len(X), len(idx), -1))

    def fit(self, X, y=None):
        self.set_seed()
        X = np.asarray(X)
        train_idx, val_idx = self._train_val_split(len(X))   # split sequences, not windows

        self._fit_scaler(self._reshape(X[train_idx]))
        windows = self._prepare_input(X[train_idx])
        val_windows = self._prepare_input(X[val_idx]) if val_idx is not None else None

        self.net_ = self.to_device(USAutoencoder(windows.shape[2], self.cfg))
        net = self.net_
        opt1 = torch.optim.AdamW([*net.encoder.parameters(), *net.decoder1.parameters()],
                                 lr=self.lr, weight_decay=self.weight_decay)
        opt2 = torch.optim.AdamW([*net.encoder.parameters(), *net.decoder2.parameters()],
                                 lr=self.lr, weight_decay=self.weight_decay)

        loader = torch.utils.data.DataLoader(windows.flatten(0, 1), batch_size=self.batch_size, shuffle=True)

        self._fit_loop(lambda epoch: self._train_epoch(loader, opt1, opt2, epoch),
                       (lambda: self._val_loss(val_windows)) if val_windows is not None else None)
        self.decision_scores_ = self._score(self._prepare_input(X))
        return self

    @torch.no_grad()
    def _val_loss(self, windows):
        """ Mean AE1 reconstruction MSE over all validation windows """
        self.net_.eval()
        loader = torch.utils.data.DataLoader(windows.flatten(0, 1), batch_size=self.batch_size)
        total, n = 0.0, 0
        for batch in loader:
            batch = self.to_device(batch)
            ae1, _, _ = self.net_(batch)
            total += self.mse(batch, ae1).item() * len(batch)
            n += len(batch)
        return total / n

    def _train_epoch(self, loader, opt1, opt2, epoch):
        self.net_.train()
        total1, total2, n = 0.0, 0.0, 0
        w = 1.0 / epoch

        for batch in loader:
            batch = self.to_device(batch)

            ae1, _, ae2_ae1 = self.net_(batch)
            loss1 = w * self.mse(batch, ae1) + (1 - w) * self.mse(batch, ae2_ae1)
            self._step(loss1, opt1)

            _, ae2, ae2_ae1 = self.net_(batch)
            loss2 = w * self.mse(batch, ae2) - (1 - w) * self.mse(batch, ae2_ae1)
            self._step(loss2, opt2)

            total1 += loss1.item() * len(batch)
            total2 += loss2.item() * len(batch)
            n += len(batch)

        return {"loss1": total1 / n, "loss2": total2 / n}

    def _step(self, loss, opt):
        self.net_.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net_.parameters(), self.grad_clip)
        opt.step()

    def _window_scores(self, batch):
        ae1, _, ae2_ae1 = self.net_(batch)
        return self.alpha * ((batch - ae1) ** 2).mean(dim=1) + self.beta * ((batch - ae2_ae1) ** 2).mean(dim=1)

    @torch.no_grad()
    def _score(self, windows):
        self.net_.eval()
        n, n_windows, _ = windows.shape
        loader = torch.utils.data.DataLoader(windows.flatten(0, 1), batch_size=self.batch_size)
        scores = np.concatenate([self._window_scores(self.to_device(b)).cpu().numpy() for b in loader])
        scores = scores.reshape(n, n_windows)
        return scores.max(axis=1) if self.aggregate == "max" else scores.mean(axis=1)

    def decision_function(self, X):
        return self._score(self._prepare_input(X))
