import copy
import random
from pathlib import Path

import numpy as np
import torch


class PyTorchUtils:
    def __init__(self, seed=None, device='auto'):
        self.seed = seed
        self._device = device
        self.set_seed()

    def set_seed(self):
        if self.seed is None:
            return
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    @property
    def device(self):
        if self._device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(self._device)

    def to_device(self, x):
        return x.to(self.device)

    def to_tensor(self, X):
        return torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))

    def _train_val_split(self, n):
        frac = self.cfg.get("validation_frac", 0.0)
        n_val = int(round(n * frac))
        if n_val == 0:
            return np.arange(n), None

        idx = np.random.default_rng(self.seed).permutation(n)
        return np.sort(idx[n_val:]), np.sort(idx[:n_val])

    def _fit_loop(self, train_epoch, val_loss=None):
        patience = self.cfg.get("patience")
        self.history_ = {"train": [], "val": []}
        self.best_epoch_ = None
        best, best_state, wait = np.inf, None, 0

        for epoch in range(1, self.epochs + 1):
            self.history_["train"].append(train_epoch(epoch))
            if val_loss is None:
                continue

            loss = float(val_loss())
            self.history_["val"].append(loss)
            if loss < best:
                best, wait, self.best_epoch_ = loss, 0, epoch
                best_state = copy.deepcopy(self.net_.state_dict())
            else:
                wait += 1
                if patience is not None and wait >= patience:
                    break

        self.stopped_epoch_ = len(self.history_["train"])
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        else:
            self.best_epoch_ = self.stopped_epoch_

    def _build_net(self):
        raise NotImplementedError

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        state = {k: v for k, v in self.__dict__.items() if k != "net_"}
        state["net_state"] = {k: v.detach().cpu() for k, v in self.net_.state_dict().items()}
        torch.save(state, path)

    @classmethod
    def load(cls, path, device=None):
        state = torch.load(path, map_location="cpu", weights_only=False)
        net_state = state.pop("net_state")

        obj = cls(state["cfg"])
        obj.__dict__.update(state)
        if device is not None:
            obj._device = device

        obj.net_ = obj.to_device(obj._build_net())
        obj.net_.load_state_dict(net_state)
        obj.net_.eval()
        return obj