"""Actor-critic policy: graph encoder + categorical head.

Encoder options (use_gnn):
  False or "mlp"  MLP on node features only (ablation: no neighbour information)
  True or "sage"  GraphSAGE-style mean aggregation (Hamilton et al., 2017)
  "gat"           Graph attention, multi-head (Velickovic et al., 2018), dense implementation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    """Multi-head graph attention over a dense adjacency mask (self-loops included)."""

    def __init__(self, hidden, heads=2):
        super().__init__()
        assert hidden % heads == 0, "hidden must be divisible by heads"
        self.heads = heads
        self.d = hidden // heads
        self.W = nn.Linear(hidden, hidden, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.d))
        self.a_dst = nn.Parameter(torch.empty(heads, self.d))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.out = nn.Linear(hidden, hidden)

    def forward(self, H, mask):
        # H: (T, n, hidden); mask: (n, n) bool, True where node j is a neighbour of i (or i == j)
        T, n, _ = H.shape
        Wh = self.W(H).view(T, n, self.heads, self.d)
        s = (Wh * self.a_src).sum(-1)  # (T, n, heads)
        t = (Wh * self.a_dst).sum(-1)  # (T, n, heads)
        e = F.leaky_relu(s.unsqueeze(2) + t.unsqueeze(1), 0.2)  # (T, i, j, heads)
        e = e.masked_fill(~mask[None, :, :, None], float("-inf"))
        alpha = torch.softmax(e, dim=2)
        out = torch.einsum("tijh,tjhd->tihd", alpha, Wh).reshape(T, n, -1)
        return F.elu(self.out(out))


class Policy(nn.Module):
    def __init__(self, feat_dim, k, hidden=64, use_gnn=True, layers=2, heads=2):
        super().__init__()
        if use_gnn is False:
            arch = "mlp"
        elif use_gnn is True:
            arch = "sage"
        else:
            arch = use_gnn
        assert arch in ("mlp", "sage", "gat"), f"unknown encoder {arch}"
        self.arch = arch
        self.use_gnn = arch != "mlp"
        self.inp = nn.Linear(feat_dim, hidden)
        if arch == "sage":
            self.self_lin = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
            self.nbr_lin = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        elif arch == "gat":
            self.gat = nn.ModuleList([GATLayer(hidden, heads) for _ in range(layers)])
        else:
            self.mlp = nn.Sequential(
                nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU()
            )
        self.actor = nn.Linear(hidden, k)
        self.critic = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def encode(self, X, A_mean):
        """X: (T, n, f) node features for T time steps; A_mean: (n, n) row-normalised adjacency."""
        H = torch.relu(self.inp(X))
        if self.arch == "sage":
            for s, nb in zip(self.self_lin, self.nbr_lin):
                H = torch.relu(s(H) + nb(torch.matmul(A_mean, H)))  # mean over neighbours
        elif self.arch == "gat":
            mask = (A_mean > 0) | torch.eye(A_mean.shape[0], dtype=torch.bool)
            for layer in self.gat:
                H = layer(H, mask)
        else:
            H = self.mlp(H)
        return H

    def forward(self, X, A_mean, cur):
        """cur: (T,) index of the node being decided at each step."""
        H = self.encode(X, A_mean)
        idx = torch.arange(H.shape[0])
        h_cur = H[idx, cur]
        pooled = H.mean(1)
        logits = self.actor(h_cur)
        value = self.critic(torch.cat([h_cur, pooled], -1)).squeeze(-1)
        return logits, value
