"""SwingGNN with encoding dropout, its variants and the parameter-matched ablations."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn, torch.nn.functional as F
import torch_geometric.nn as pyg
import models as M
from models import SwingLayer, EDGE_DIM, INT_DIM, PHYS_DIM


def enc_dropout(x, p, training):
    """node-level encoding dropout: zero a node's whole encoding vector (all columns except P = col 0) with prob p."""
    if not training or p <= 0:
        return x
    keep = (torch.rand(x.size(0), 1) > p).float()
    return torch.cat([x[:, :1], x[:, 1:] * keep], 1)


class Trunk(nn.Module):
    """encoder -> L layers -> jumping-knowledge concat. layer in {swing, gcn, none}."""
    def __init__(self, in_dim, hidden, layers, layer="swing"):
        super().__init__()
        self.layer = layer
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        if layer == "swing":
            self.layers = nn.ModuleList([SwingLayer(hidden) for _ in range(layers)])
        elif layer == "gcn":
            self.layers = nn.ModuleList([pyg.GCNConv(hidden, hidden) for _ in range(layers)])
        else:
            self.layers = nn.ModuleList()
        self.out_dim = hidden * (len(self.layers) + 1)

    def forward(self, x, ei, ea):
        x = self.enc(x); hs = [x]
        for lay in self.layers:
            x = lay(x, ei, ea) if self.layer == "swing" else x + F.relu(lay(x, ei))
            hs.append(x)
        return torch.cat(hs, 1)


def head(d, h):
    return nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, 1))


class Single(nn.Module):
    """SwingGNN variants. feats in {full, int, P}; pd = encoding dropout."""
    def __init__(self, feats="int", hidden=64, layers=4, layer="swing", pd=0.0):
        super().__init__()
        self.feats, self.pd = feats, pd
        ind = {"full": PHYS_DIM, "int": INT_DIM, "P": 1}[feats]
        self.trunk = Trunk(ind, hidden, layers, layer); self.head = head(self.trunk.out_dim, hidden)

    def forward(self, data):
        if self.feats == "P":
            x, ea = data.xp, torch.zeros(data.edge_index.shape[1], EDGE_DIM)
        else:
            x, ea = (data.xf if self.feats == "full" else data.xi), data.ea
            x = enc_dropout(x, self.pd, self.training)
        return torch.sigmoid(self.head(self.trunk(x, data.edge_index, ea))).squeeze(-1)


class ZooPD(M.ZooGNN):
    """generic GNN fed the size-intensive encodings with the same encoding dropout (p=0.3) as SwingGNN."""
    def __init__(self, conv, pd=0.3):
        super().__init__(conv, in_dim=INT_DIM, use_phys="int"); self.pd = pd

    def forward(self, data):
        x = F.relu(self.enc(enc_dropout(data.xi, self.pd, self.training))); x0 = x
        for i, conv in enumerate(self.convs):
            h = conv(x, x0, data.edge_index) if self.conv_name == "GCNII" else conv(x, data.edge_index)
            x = x + F.relu(self.norms[i](h))
        return torch.sigmoid(self.head(x)).squeeze(-1)


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def matched(builder, target, lo=16, hi=256):
    """smallest hidden size whose parameter count is >= 0.9*target (and report it)."""
    best = None
    for h in range(lo, hi + 1, 2):
        m = builder(h)
        if nparams(m) >= 0.9 * target:
            return m, h
        best = (m, h)
    return best


def build(name):
    if name == "SwingGNN-int-pd": return Single("int", pd=0.3)          # SwingGNN as reported
    if name.endswith("+int-pd"): return ZooPD(name[:-7])
    # parameter-matched ablations; reference model = name suffix after '@'
    if "@" in name:
        abl, ref = name.split("@")
        tgt = nparams(build(ref))
        pd = 0.3 if ref.endswith("pd") else 0.0
        if abl == "noPhys":
            m, h = matched(lambda h: Single("P", hidden=h), tgt)
        elif abl == "noMP":
            m, h = matched(lambda h: Single("int", hidden=h, layer="none", pd=pd), tgt, hi=1024)
        elif abl == "GCNlayer":
            m, h = matched(lambda h: Single("int", hidden=h, layer="gcn", pd=pd), tgt)
        else:
            raise ValueError(name)
        m.matched_hidden = h
        return m
    return M.build(name)
