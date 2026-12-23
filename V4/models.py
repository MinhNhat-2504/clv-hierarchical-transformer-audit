"""Forecasting models. All neural models except HT-orig use a zero-inflated lognormal (ZILN) head
and output the conditional mean p * exp(mu + sigma^2 / 2)."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def ziln_loss(out, y):
    logit, mu, sigma = out
    pos = (y > 0).float()
    nll = sigma.log() + 0.5 * ((y.clamp_min(1e-4).log() - mu) / sigma) ** 2
    return F.binary_cross_entropy_with_logits(logit, pos) + (pos * nll).mean()


def ziln_mean(out):
    logit, mu, sigma = out
    return logit.sigmoid() * (mu + sigma ** 2 / 2).exp()


class Head(nn.Module):
    def __init__(self, w, center):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 3))
        self.center = center

    def forward(self, z):
        logit, mu, s = self.net(z).unbind(1)
        return logit, mu + self.center, 0.1 + 1.9 * s.sigmoid()


class PointwiseBlock(nn.Module):
    """Replace one attention sublayer using its same four w-by-w affine maps.

    All four still learn, but no operation here combines different tokens.
    The post-norm residual and feed-forward sublayers are the original ones.
    """

    def __init__(self, layer):
        super().__init__()
        self.weight = layer.self_attn.in_proj_weight
        self.bias = layer.self_attn.in_proj_bias
        self.out = layer.self_attn.out_proj
        self.mix_dropout = nn.Dropout(layer.self_attn.dropout)
        self.dropout1, self.norm1 = layer.dropout1, layer.norm1
        self.linear1, self.linear2 = layer.linear1, layer.linear2
        self.dropout, self.activation = layer.dropout, layer.activation
        self.dropout2, self.norm2 = layer.dropout2, layer.norm2

    def forward(self, x):
        a, b, v = F.linear(x, self.weight, self.bias).chunk(3, -1)
        z = self.out(self.mix_dropout(v + F.silu(a) * b))
        x = self.norm1(x + self.dropout1(z))
        z = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.norm2(x + self.dropout2(z))


class PointwiseEncoder(nn.Sequential):
    def forward(self, x, src_key_padding_mask):
        # Padded tokens cannot affect valid ones. SeqNet applies the original
        # masks to the mean at both levels, including fully empty invoices.
        return super().forward(x)


class SeqNet(nn.Module):
    """mode: 'RFM' (MLP on RFM), 'HT' (line-level + invoice-level Transformer, gated with RFM),
    'HT-seq' (HT without the RFM branch), 'LSTM' (invoice-level LSTM gated with RFM),
    'HT-pool' (position-wise gated projections and the two original masked means)."""

    def __init__(self, mode, center, width=32, layers=1, heads=2, dropout=0.1, rfm_dim=3, n_inv=16):
        super().__init__()
        assert mode in ('RFM', 'HT', 'HT-seq', 'LSTM', 'HT-pool'), mode
        w = width
        self.mode = mode
        self.rfm = nn.Sequential(nn.Linear(rfm_dim, w), nn.SiLU(), nn.Linear(w, w))
        if mode != 'RFM':
            self.emb = nn.Embedding(4097, 8, padding_idx=0)
            self.line = nn.Sequential(nn.Linear(10, w), nn.SiLU(), nn.Linear(w, w))
            self.inv = nn.Linear(2, w)
            self.time = nn.Linear(2, w, bias=False)
            self.pos = nn.Parameter(torch.randn(n_inv, w) * 0.05)
            if mode.startswith('HT'):
                mk = lambda: nn.TransformerEncoderLayer(w, heads, 2 * w, dropout, batch_first=True)
                self.local = nn.TransformerEncoder(mk(), 1, enable_nested_tensor=False)
                self.glob = nn.TransformerEncoder(mk(), layers, enable_nested_tensor=False)
            else:
                self.cell = nn.LSTM(w, w, num_layers=layers, batch_first=True)
            self.gate = nn.Linear(2 * w, w)
        self.head = Head(w, center)
        if mode == 'HT-pool':
            # Convert after init so shared weights and RNG states match HT exactly.
            self.local = PointwiseEncoder(*(PointwiseBlock(m) for m in self.local.layers))
            self.glob = PointwiseEncoder(*(PointwiseBlock(m) for m in self.glob.layers))

    def forward(self, r, inv, prod, num):
        a = self.rfm(r)
        if self.mode == 'RFM':
            return self.head(a)
        B, S, Ln = prod.shape
        valid_inv = inv[:, :, 0] > 0
        line_mask = prod > 0
        x = self.line(torch.cat([self.emb(prod.long()), num], -1))          # B,S,L,w
        if self.mode.startswith('HT'):
            flat = x.reshape(B * S, Ln, -1)
            m = line_mask.reshape(B * S, Ln).clone()
            m[:, 0] |= ~m.any(1)                                              # keep empty slots finite
            flat = self.local(flat, src_key_padding_mask=~m)
            x = flat.reshape(B, S, Ln, -1)
        lm = line_mask.unsqueeze(-1).float()
        e = (x * lm).sum(2) / lm.sum(2).clamp_min(1)                          # invoice vectors
        e = e + self.inv(inv[..., :2]) + self.time(inv[..., 2:]) + self.pos
        e = e * valid_inv.unsqueeze(-1)
        if self.mode.startswith('HT'):
            h = self.glob(e, src_key_padding_mask=~valid_inv)
            vm = valid_inv.unsqueeze(-1).float()
            b = (h * vm).sum(1) / vm.sum(1)
        else:
            b = self.cell(e)[0][:, -1]                                       # right-aligned: last step = latest invoice
        if self.mode == 'HT-seq':
            return self.head(b)
        g = self.gate(torch.cat([a, b], 1)).sigmoid()
        return self.head(g * a + (1 - g) * b)


class PrototypeHT(nn.Module):
    """Architecture of the original prototype: 20 line revenues -> 5 groups of 4,
    a 'local' and a 'global' Transformer encoder (2 layers each), MSE on log1p(CLV)."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.LayerNorm(64))
        mk = lambda: nn.TransformerEncoderLayer(64, 4, dropout=0.2, batch_first=True)
        self.local_transformer = nn.TransformerEncoder(mk(), 2, enable_nested_tensor=False)
        self.global_transformer = nn.TransformerEncoder(mk(), 2, enable_nested_tensor=False)
        self.fc = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x):
        x = self.embedding(x)
        x = self.local_transformer(x)
        x = self.global_transformer(x)
        return self.fc(x.mean(1)).squeeze(-1)


def fit_prototype(seed, xtr, ytr, xte, epochs=100, batch=32, lr=1e-3):
    """Exact training recipe of the prototype script (AdamW, ReduceLROnPlateau, log1p target)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = PrototypeHT().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)
    X = torch.tensor(xtr, dtype=torch.float32, device=DEV)
    Y = torch.tensor(np.log1p(ytr), dtype=torch.float32, device=DEV)
    g = torch.Generator(device='cpu').manual_seed(seed)
    for _ in range(epochs):
        net.train()
        tot = torch.zeros((), device=DEV)
        idx = torch.randperm(len(Y), generator=g).split(batch)
        for j in idx:
            opt.zero_grad()
            loss = F.mse_loss(net(X[j]), Y[j])
            loss.backward()
            opt.step()
            tot += loss.detach()                 # one host sync per epoch instead of per step
        sch.step(tot.item() / len(idx))
    net.eval()
    xt = torch.tensor(xte, dtype=torch.float32, device=DEV)
    with torch.no_grad():                        # chunked inference (large fast-path batches crashed on CUDA)
        p = torch.cat([net(xt[i:i + 1024]) for i in range(0, len(xt), 1024)])
    return np.expm1(p.cpu().numpy())


def fit_neural(mode, seed, train, test, y, width=32, layers=1, heads=2, dropout=0.1,
               lr=0.003, epochs=20, wd=0.01, batch=256, rfm_dim=3, n_inv=16, chunk=1024):
    torch.manual_seed(seed)
    yt = torch.tensor(y, dtype=torch.float32, device=DEV)
    center = yt[yt > 0].log().mean().item()
    net = SeqNet('RFM' if mode == 'RFM-NN' else mode, center, width, layers, heads, dropout, rfm_dim, n_inv).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator(device='cpu').manual_seed(seed)
    for _ in range(epochs):
        net.train()
        for j in torch.randperm(len(yt), generator=g).split(batch):
            loss = ziln_loss(net(*(v[j] for v in train)), yt[j])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(test[0]), chunk):
            out.append(ziln_mean(net(*(v[i:i + chunk] for v in test))))
    p = torch.cat(out).cpu().numpy().astype(np.float64)
    assert np.isfinite(p).all()
    return p


def tree(model, seed, params):
    from sklearn.ensemble import RandomForestRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    p = dict(params)
    if model == 'RF':
        return RandomForestRegressor(n_estimators=p['n'], max_depth=p['depth'], min_samples_leaf=p['leaf'],
                                     max_features=p['features'], random_state=seed, n_jobs=8)
    if model == 'LightGBM':
        return LGBMRegressor(n_estimators=p['n'], learning_rate=p['lr'], num_leaves=p['leaves'],
                             min_child_samples=p['leaf'], subsample=0.85, subsample_freq=1,
                             random_state=seed, verbosity=-1, n_jobs=8)
    return XGBRegressor(n_estimators=p['n'], learning_rate=p['lr'], max_depth=p['depth'],
                        min_child_weight=p['leaf'], subsample=0.85, random_state=seed, n_jobs=8)
