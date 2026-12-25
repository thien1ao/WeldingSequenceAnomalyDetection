import copy
import random

import numpy as np
import torch
import torch.nn.functional as F


LOSSES = ("mse", "mae", "rmse", "huber")


def reconstruction_loss(x_hat, x, loss="mse", delta=1.0):
    """ Error per sequence: [N, F, T] --> [N,] """
    if loss == "mse":
        return ((x_hat - x) ** 2).mean(dim=(1, 2))

    if loss == "mae":
        return (x_hat - x).abs().mean(dim=(1, 2))

    if loss == "rmse":
        # eps: gradient of sqrt is infinite at 0
        return torch.sqrt(((x_hat - x) ** 2).mean(dim=(1, 2)) + 1e-12)

    if loss == "huber":
        return F.huber_loss(x_hat, x, reduction="none", delta=delta).mean(dim=(1, 2))

    raise ValueError(f"Unknown loss '{loss}', available: {LOSSES}")


class PyTorchUtils:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model_name = type(self).__name__
        self.seq_len = cfg["seq_len"]
        self.epochs = cfg["epochs"]
        self.batch_size = cfg["batch_size"]
        self.lr = cfg["lr"]
        self.weight_decay = cfg["weight_decay"]
        self.grad_clip = cfg["grad_clip"]
        self.patience = cfg["patience"]
        self.seed = cfg["seed"]
        self.loss = cfg.get("loss", "mse")
        self.huber_delta = cfg.get("huber_delta", 1.0)

        if self.loss not in LOSSES:
            raise ValueError(f"Unknown loss '{self.loss}', available: {LOSSES}")

        device = cfg["device"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.set_seed()

    def set_seed(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def to_device(self, x):
        return x.to(self.device)

    def to_tensor(self, x):
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))

    def _reshape(self, x):
        """ [N, F*T] --> [N, F, T] """
        x = np.asarray(x, dtype=np.float32)
        return x.reshape(len(x), -1, self.seq_len)

    def decision_function(self, x):
        return self._score(self._prepare_input(x))

    def _train_val_split(self, n):
        n_val = int(round(n * self.cfg["validation_frac"]))
        if n_val == 0:
            return np.arange(n), None

        idx = np.random.default_rng(self.seed).permutation(n)
        return idx[n_val:], idx[:n_val]

    def _fit_scaler(self, x):
        self.mu_, self.sigma_ = x.mean(axis=(0, 2)), x.std(axis=(0, 2))
        self.sigma_[self.sigma_ < 1e-6] = 1.0

    def fit(self, x, y=None):
        self.set_seed()
        x = np.asarray(x)

        train_idx, val_idx = self._train_val_split(len(x))
        self._fit_scaler(self._reshape(x[train_idx]))
        x_train, x_val = self._prepare_input(x[train_idx]), self._prepare_input(x[val_idx])

        self.net_ = self.to_device(self.build_net(len(self.mu_)))
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loader = torch.utils.data.DataLoader(x_train, batch_size=self.batch_size, shuffle=True)

        self._fit_loop(lambda: self._train_epoch(loader, opt), lambda: self._score(x_val).mean())
        self.decision_scores_ = self._score(self._prepare_input(x))
        return self

    def _fit_loop(self, train_epoch, val_loss):
        print(f"=== {self.model_name}, loss {self.loss}, seed {self.seed} ===")

        self.history_ = {"train": [], "val": []}
        best_loss, best_epoch, best_weights = np.inf, 0, None

        for epoch in range(1, self.epochs + 1):
            train, val = train_epoch(), float(val_loss())
            self.history_["train"].append(train)
            self.history_["val"].append(val)

            if val < best_loss:
                best_loss, best_epoch = val, epoch
                best_weights = copy.deepcopy(self.net_.state_dict())

            if epoch % 5 == 0:
                print(f"epoch {epoch}: train={train:.4f} val={val:.4f} best={best_loss:.4f}")

            if epoch - best_epoch >= self.patience:
                print(f"early stop at epoch {epoch}, best={best_loss:.4f} (epoch {best_epoch})")
                break

        self.net_.load_state_dict(best_weights)

    def _train_epoch(self, loader, opt):
        self.net_.train()
        total, n = 0.0, 0

        for batch in loader:
            batch = self.to_device(batch)
            opt.zero_grad()
            loss = self._reconstruction_error(batch).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net_.parameters(), self.grad_clip)
            opt.step()
            total += loss.item() * len(batch)
            n += len(batch)

        return total / n

    def _reconstruction_error(self, batch):
        return reconstruction_loss(self.net_(batch), batch, self.loss, self.huber_delta)

    @torch.no_grad()
    def _score(self, x):
        self.net_.eval()
        loader = torch.utils.data.DataLoader(x, batch_size=self.batch_size)
        return np.concatenate([self._reconstruction_error(self.to_device(b)).cpu().numpy() for b in loader])

  
