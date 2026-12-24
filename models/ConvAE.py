import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.torch_utility import PyTorchUtils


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

        return self.decoder_conv2(z)


class ConvAE(PyTorchUtils):
    def build_net(self, n_features):
        return ConvAutoencoder(n_features, self.cfg)

    def _prepare_input(self, x):
        """ [N, F*T] --> [N, F, T] """
        x = self._reshape(x)
        return self.to_tensor((x - self.mu_[:, None]) / self.sigma_[:, None])

    @torch.no_grad()
    def reconstruct(self, x):
        self.net_.eval()
        x = self._prepare_input(x)
        loader = torch.utils.data.DataLoader(x, batch_size=self.batch_size)
        x_hat = torch.cat([self.net_(self.to_device(b)).cpu() for b in loader])

        return x.numpy(), x_hat.numpy()