import torch
import torch.nn as nn
from src.utils.torch_utility import PyTorchUtils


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
    def build_net(self, n_features):
        return LSTMAutoencoder(n_features, self.cfg)

    def _prepare_input(self, x):
        """ [N, F*T] --> [N, T, F] """
        x = self._reshape(x).transpose(0, 2, 1)
        return self.to_tensor((x - self.mu_) / self.sigma_)

    @torch.no_grad()
    def reconstruct(self, x):
        self.net_.eval()
        x = self._prepare_input(x)
        loader = torch.utils.data.DataLoader(x, batch_size=self.batch_size)
        x_hat = torch.cat([self.net_(self.to_device(b)).cpu() for b in loader])

        return x.numpy().transpose(0, 2, 1), x_hat.numpy().transpose(0, 2, 1)
        
        
    

    