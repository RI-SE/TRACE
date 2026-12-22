# training/lstmvae_single.py

import torch
import torch.nn as nn


class LSTMVAE_Single(nn.Module):
    """
    Residual + path embedding LSTM-VAE
    -------------------------------------------------------
    Input per step = [d_norm, d_dot_norm, psi_norm, psi_dot_norm, path_emb(8)]
    Latent size = latent_dim
    Hidden size = hidden_dim
    """

    def __init__(self,
                 num_paths,
                 latent_dim=16,
                 hidden_dim=128,
                 emb_dim=8):
        super().__init__()

        self.num_paths = num_paths
        self.emb_dim = emb_dim

        # path embedding
        self.path_emb = nn.Embedding(num_paths, emb_dim)

        # 4 residual features + emb_dim
        self.input_dim = 4 + emb_dim

        # encoder LSTM
        self.encoder = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )
        self.to_mu = nn.Linear(hidden_dim, latent_dim)
        self.to_logvar = nn.Linear(hidden_dim, latent_dim)

        # decoder input = latent expanded + path embedding
        self.decoder_in_dim = latent_dim + emb_dim

        self.decoder = nn.LSTM(
            input_size=self.decoder_in_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )
        self.to_output = nn.Linear(hidden_dim, 4)   # predict normalized residuals

    def encode(self, x, path_id):
        """
        x: (B,T,4)
        path_id: (B,) integers
        """
        B, T, _ = x.shape
        emb = self.path_emb(path_id)            # (B,8)
        emb_exp = emb.unsqueeze(1).repeat(1,T,1)
        x_in = torch.cat([x, emb_exp], dim=2)   # (B,T,4+8)

        _, (h_last, _) = self.encoder(x_in)
        h_last = h_last[-1]

        mu = self.to_mu(h_last)
        logvar = self.to_logvar(h_last)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, path_id, seq_len):
        """
        z: (B, latent)
        path_id: (B,)
        """
        B = z.shape[0]
        emb = self.path_emb(path_id)                   # (B,8)
        emb = emb.unsqueeze(1)                         # (B,1,8)
        z = z.unsqueeze(1)                             # (B,1,L)
        z_exp = z.repeat(1, seq_len, 1)                # (B,T,L)
        emb_exp = emb.repeat(1, seq_len, 1)            # (B,T,8)

        dec_in = torch.cat([z_exp, emb_exp], dim=2)    # (B,T,L+8)
        out, _ = self.decoder(dec_in)
        res = self.to_output(out)                      # (B,T,4)
        return res

    def forward(self, x, path_id):
        mu, logvar = self.encode(x, path_id)
        z = self.reparameterize(mu, logvar)
        dec = self.decode(z, path_id, seq_len=x.shape[1])
        return dec, mu, logvar

# import torch
# import torch.nn as nn

# class LSTMVAE_Single(nn.Module):
#     def __init__(self, input_dim=7, latent_dim=8, hidden_dim=64):
#         super().__init__()

#         self.hidden_dim = hidden_dim
#         self.latent_dim = latent_dim

#         # Encoder LSTM
#         self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)

#         # Latent space
#         self.fc_mu = nn.Linear(hidden_dim, latent_dim)
#         self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

#         # Decoder
#         self.decoder_lstm = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
#         self.fc_out = nn.Linear(hidden_dim, input_dim)

#     def encode(self, x):
#         h, _ = self.encoder(x)   # (B, T, H)
#         h_last = h[:, -1, :]
#         mu = self.fc_mu(h_last)
#         logvar = self.fc_logvar(h_last)
#         z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
#         return z, mu, logvar

#     def decode(self, z, seq_len):
#         z_seq = z.unsqueeze(1).repeat(1, seq_len, 1)
#         h, _ = self.decoder_lstm(z_seq)
#         out = self.fc_out(h)
#         return out

#     def forward(self, x):
#         B, T, _ = x.shape
#         z, mu, logvar = self.encode(x)
#         recon = self.decode(z, T)
#         return recon, mu, logvar