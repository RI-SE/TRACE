# training/lstmvae_pair.py
import torch
import torch.nn as nn


class LSTMVAE_Pair(nn.Module):
    """
    Full Residual Pair-Vehicle LSTM-VAE (Option B1)
    ------------------------------------------------------------
    Input per timestep:
        12 normalized residual features:
          v1: d_norm, d_dot_norm, psi_norm, psi_dot_norm
          v2: d_norm, d_dot_norm, psi_norm, psi_dot_norm
          pair: d_rel_norm, psi_rel_norm, dist_norm, dv_norm

    Additional conditioning:
        - path1 embedding (8 dims)
        - path2 embedding (8 dims)

    Final input size = 12 + 8 + 8 = 28 dims per timestep.
    Decoder outputs (T, 12) normalized residuals.

    Arguments:
        num_paths: total number of centerlines from paths_library.json
        latent_dim: latent space size
        hidden_dim: LSTM hidden size
        emb_dim: embedding dimensions for each path (default 8)
    """

    def __init__(self,
                 num_paths: int,
                 latent_dim: int = 16,
                 hidden_dim: int = 128,
                 emb_dim: int = 8):
        super().__init__()

        self.num_paths = num_paths
        self.emb_dim = emb_dim

        # -------------------------------------------------------------
        # Path embeddings (2 vehicles)
        # -------------------------------------------------------------
        self.path_emb = nn.Embedding(num_paths, emb_dim)

        # Total input dimension = 12 residuals + 8 emb1 + 8 emb2
        self.input_dim = 12 + emb_dim * 2

        # -------------------------------------------------------------
        # Encoder
        # -------------------------------------------------------------
        self.encoder = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            num_layers=1
        )
        self.to_mu = nn.Linear(hidden_dim, latent_dim)
        self.to_logvar = nn.Linear(hidden_dim, latent_dim)

        # -------------------------------------------------------------
        # Decoder input per step = latent + two path embeddings
        # -------------------------------------------------------------
        self.decoder_in_dim = latent_dim + emb_dim * 2
        self.decoder = nn.LSTM(
            input_size=self.decoder_in_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            num_layers=1
        )
        self.to_output = nn.Linear(hidden_dim, 12)  # 12 normalized residuals

    # ------------------------------------------------------------------
    # ENCODER
    # ------------------------------------------------------------------
    def encode(self, x, path1_id, path2_id):
        """
        x: (B, T, 12) residuals
        path1_id, path2_id: (B,) int indices
        """

        B, T, _ = x.shape

        emb1 = self.path_emb(path1_id)  # (B,8)
        emb2 = self.path_emb(path2_id)  # (B,8)

        # broadcast to sequence length
        e1 = emb1.unsqueeze(1).repeat(1, T, 1)
        e2 = emb2.unsqueeze(1).repeat(1, T, 1)

        x_in = torch.cat([x, e1, e2], dim=2)  # (B,T,28)

        # Run encoder
        _, (h_last, _) = self.encoder(x_in)
        h_last = h_last[-1]  # (B,hidden)

        mu = self.to_mu(h_last)
        logvar = self.to_logvar(h_last)
        return mu, logvar

    # ------------------------------------------------------------------
    # Reparameterization
    # ------------------------------------------------------------------
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    # ------------------------------------------------------------------
    # DECODER
    # ------------------------------------------------------------------
    def decode(self, z, path1_id, path2_id, seq_len):
        """
        z: (B,latent_dim)
        returns (B,T,12)
        """
        B = z.size(0)

        emb1 = self.path_emb(path1_id)  # (B,8)
        emb2 = self.path_emb(path2_id)  # (B,8)

        # expand to T
        z_exp = z.unsqueeze(1).repeat(1, seq_len, 1)
        e1_exp = emb1.unsqueeze(1).repeat(1, seq_len, 1)
        e2_exp = emb2.unsqueeze(1).repeat(1, seq_len, 1)

        dec_in = torch.cat([z_exp, e1_exp, e2_exp], dim=2)  # (B,T,L+16)

        out, _ = self.decoder(dec_in)
        res = self.to_output(out)  # (B,T,12)
        return res

    # ------------------------------------------------------------------
    # FORWARD
    # ------------------------------------------------------------------
    def forward(self, x, path1_id, path2_id):
        """
        x: (B,T,12)
        path1_id, path2_id: (B,)
        """
        mu, logvar = self.encode(x, path1_id, path2_id)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, path1_id, path2_id, seq_len=x.shape[1])
        return recon, mu, logvar