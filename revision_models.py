"""Model variants added for the revision: information-controlled ablations, design comparisons,
baselines that receive the same node and line encodings as SwingGNN, and width variants."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn, torch.nn.functional as F
import torch_geometric.nn as pyg
from torch_geometric.utils import scatter, add_remaining_self_loops, dropout_edge
import swing_variants as M3
from models import EDGE_DIM, INT_DIM

# column order of the five line encodings: loading |sin|, cos, R_ij, K R^J_ij, signed flow
EDGE_COLS = ["load", "cos", "R", "RJ", "signed"]


class SwingVariant(M3.Single):
    """SwingGNN (32 node encodings, 5 line encodings, swing layers, JK readout) with switches:
    node_keep: 0/1 mask over the 32 node encodings (masked columns sit at the training mean = 0 after standardization)
    edge_keep: 0/1 mask over the 5 line encodings
    reg: 'enc' (node-wise encoding dropout, the paper's choice), 'none', 'dropnode' (whole feature vector incl. P,
         rescaled by 1/(1-p), Feng et al. 2020), 'feat' (element-wise dropout on encodings), 'dropedge' (DropEdge),
         'token' (dropped encodings replaced by a learned vector), 'indicator' (dropped encodings at the mean plus a
         0/1 channel that marks the drop)
    jk: jumping-knowledge readout (True) or last layer only (False)
    loss: 'mse' or 'bce'"""
    def __init__(self, node_keep=None, edge_keep=None, reg="enc", p=0.3, hidden=64, layers=4, jk=True, loss="mse"):
        in_extra = 1 if reg == "indicator" else 0
        super().__init__("int", hidden=hidden, layers=layers, pd=0.0)
        if in_extra:
            self.trunk = M3.Trunk(INT_DIM + 1, hidden, layers, "swing")
        self.jk, self.reg, self.p, self.loss, self.hidden = jk, reg, p, loss, hidden
        hd = self.trunk.out_dim if jk else hidden
        self.head = M3.head(hd, hidden)
        self.register_buffer("node_keep", torch.ones(INT_DIM) if node_keep is None else torch.as_tensor(node_keep, dtype=torch.float32))
        self.register_buffer("edge_keep", torch.ones(EDGE_DIM) if edge_keep is None else torch.as_tensor(edge_keep, dtype=torch.float32))
        if reg == "token":
            self.token = nn.Parameter(torch.zeros(INT_DIM - 1))

    def _node_input(self, data):
        x = data.xi * self.node_keep
        if not self.training or self.p <= 0 or self.reg in ("none", "dropedge"):
            return torch.cat([x, torch.zeros(x.size(0), 1)], 1) if self.reg == "indicator" else x
        n = x.size(0)
        if self.reg == "enc":
            return M3.enc_dropout(x, self.p, True)
        if self.reg == "dropnode":
            keep = (torch.rand(n, 1) > self.p).float()
            return x * keep / (1.0 - self.p)
        if self.reg == "feat":
            return torch.cat([x[:, :1], F.dropout(x[:, 1:], self.p, True)], 1)
        keep = (torch.rand(n, 1) > self.p).float()
        if self.reg == "token":
            rest = x[:, 1:] * keep + (1 - keep) * self.token * self.node_keep[1:]
            return torch.cat([x[:, :1], rest], 1)
        if self.reg == "indicator":
            return torch.cat([x[:, :1], x[:, 1:] * keep, 1 - keep], 1)
        raise ValueError(self.reg)

    def forward(self, data):
        x = self._node_input(data)
        ei, ea = data.edge_index, data.ea * self.edge_keep
        if self.training and self.reg == "dropedge" and self.p > 0:
            ei, mask = dropout_edge(ei, p=self.p, force_undirected=False, training=True)
            ea = ea[mask]
        hs = self.trunk(x, ei, ea)
        h = hs if self.jk else hs[:, -self.hidden:]
        return torch.sigmoid(self.head(h)).squeeze(-1)


class EdgeAwareGNN(nn.Module):
    """Generic GNN that receives the same inputs as SwingGNN: 32 node encodings with encoding dropout (p=0.3)
    and the 5 line encodings as edge attributes. conv in {GINE, TransformerConv}."""
    def __init__(self, conv, hidden=64, layers=4, p=0.3, node_keep=None, edge_keep=None):
        super().__init__()
        self.p = p
        self.register_buffer("node_keep", torch.ones(INT_DIM) if node_keep is None else torch.as_tensor(node_keep, dtype=torch.float32))
        self.register_buffer("edge_keep", torch.ones(EDGE_DIM) if edge_keep is None else torch.as_tensor(edge_keep, dtype=torch.float32))
        self.enc = nn.Sequential(nn.Linear(INT_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        for _ in range(layers):
            if conv == "GINE":
                c = pyg.GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)), edge_dim=EDGE_DIM)
            elif conv == "TransformerConv":
                c = pyg.TransformerConv(hidden, hidden // 4, heads=4, edge_dim=EDGE_DIM)
            else:
                raise ValueError(conv)
            self.convs.append(c); self.norms.append(nn.LayerNorm(hidden))
        self.head = M3.head(hidden * (layers + 1), hidden)

    def forward(self, data):
        x = self.enc(M3.enc_dropout(data.xi * self.node_keep, self.p, self.training)); hs = [x]
        ea = data.ea * self.edge_keep
        for c, nrm in zip(self.convs, self.norms):
            x = nrm(x + F.relu(c(x, data.edge_index, ea))); hs.append(x)
        return torch.sigmoid(self.head(torch.cat(hs, 1))).squeeze(-1)


class GraphCONEnc(nn.Module):
    """Graph-coupled oscillator network (Rusch et al. 2022, GraphCON-GCN, dt = alpha = gamma = 1) on the
    32 node encodings with encoding dropout."""
    def __init__(self, hidden=64, layers=8, p=0.3):
        super().__init__()
        self.p, self.nl = p, layers
        self.enc = nn.Linear(INT_DIM, hidden); self.res = nn.Linear(hidden, hidden)
        self.conv = pyg.GCNConv(hidden, hidden); self.dec = M3.head(hidden, hidden)

    def forward(self, data):
        Y = self.enc(M3.enc_dropout(data.xi, self.p, self.training)); X = Y
        for _ in range(self.nl):
            Y = Y + (torch.relu(self.conv(X, data.edge_index) + self.res(X) - self.conv.lin(X)) - Y - X)
            X = X + Y
        return torch.sigmoid(self.dec(X)).squeeze(-1)


class GRANDEnc(nn.Module):
    """GRAND-l (Chamberlain et al. 2021): dx/dt = sigmoid(a)(A_rw x - x) + b x0 with random-walk normalized
    adjacency and self loops, fourth-order Runge-Kutta with step 1 up to T = 3, on the 32 node encodings with
    encoding dropout."""
    def __init__(self, hidden=64, T=3.0, p=0.3):
        super().__init__()
        self.p, self.T = p, T
        self.m1 = nn.Sequential(nn.Linear(INT_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.m2 = M3.head(hidden, hidden)
        self.a = nn.Parameter(torch.tensor(0.0)); self.b = nn.Parameter(torch.tensor(0.0))

    def forward(self, data):
        n = data.xi.size(0)
        ei, w = add_remaining_self_loops(data.edge_index, torch.ones(data.edge_index.shape[1]), 1.0, n)
        deg = scatter(w, ei[0], dim=0, dim_size=n, reduce="sum"); w = w / deg[ei[0]]
        x0 = self.m1(M3.enc_dropout(data.xi, self.p, self.training))

        def f(x):
            ax = scatter(w[:, None] * x[ei[1]], ei[0], dim=0, dim_size=n, reduce="sum")
            return torch.sigmoid(self.a) * (ax - x) + self.b * x0

        x, h = x0, 1.0
        for _ in range(int(self.T)):
            k1 = f(x); k2 = f(x + h / 2 * k1); k3 = f(x + h / 2 * k2); k4 = f(x + h * k3)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return torch.sigmoid(self.m2(F.relu(x))).squeeze(-1)


class DBGNNEnc(nn.Module):
    """DBGNN (two Dirac-Bianconi layers of 12 steps, width 32) that receives the node encodings of SwingGNN with
    encoding dropout and the line encodings in place of the injected power and the unit line features."""
    def __init__(self, node_keep=None, edge_keep=None, hidden=32, K=2, T=12, p=0.3):
        super().__init__()
        from models import LinDBLayer
        self.register_buffer("node_keep", torch.ones(INT_DIM) if node_keep is None else torch.as_tensor(node_keep, dtype=torch.float))
        self.register_buffer("edge_keep", torch.ones(EDGE_DIM) if edge_keep is None else torch.as_tensor(edge_keep, dtype=torch.float))
        self.n_in, self.e_in = nn.Linear(INT_DIM, hidden), nn.Linear(EDGE_DIM, hidden)
        self.layers = nn.ModuleList([LinDBLayer(hidden, hidden, 0.014, 0.0019) for _ in range(K)])
        self.skip_n = nn.Linear(INT_DIM + hidden, hidden); self.skip_e = nn.Linear(EDGE_DIM + hidden, hidden)
        self.T, self.p = T, p; self.out = nn.Linear(hidden, 1)

    def forward(self, data):
        xn_in = M3.enc_dropout(data.xi * self.node_keep, self.p, self.training); xe_in = data.ea * self.edge_keep
        x, e = self.n_in(xn_in), self.e_in(xe_in)
        for lay in self.layers:
            for _ in range(self.T):
                x, e = lay(x, data.edge_index, e)
            x = self.skip_n(torch.cat([xn_in, x], 1)); e = self.skip_e(torch.cat([xe_in, e], 1))
        return torch.sigmoid(self.out(x)).squeeze(-1)


def build(name, INT_NAMES, GROUPS):
    """Returns a model for a revision variant name or None."""
    def mask_groups(groups):
        keep = torch.ones(INT_DIM)
        for g in groups:
            for c in GROUPS[g]: keep[INT_NAMES.index(c)] = 0.0
        return keep
    if name == "Final-noOP":      # no operating-point information on nodes or lines
        return SwingVariant(node_keep=mask_groups(["stabres", "flow", "linresp"]), edge_keep=[0, 0, 1, 0, 0])
    if name == "Final-noOPnode":  # operating-point node encodings removed, line encodings kept
        return SwingVariant(node_keep=mask_groups(["stabres", "flow", "linresp"]))
    if name == "Final-noOPline":  # node encodings kept, operating-point line encodings removed (R_ij kept)
        return SwingVariant(edge_keep=[0, 0, 1, 0, 0])
    if name == "Final-toporesist":  # topological set without the tree structure (power, local topology, resistances; line R_ij)
        return SwingVariant(node_keep=mask_groups(["tree", "stabres", "flow", "linresp"]), edge_keep=[0, 0, 1, 0, 0])
    if name == "Final-topotree":  # power, local topology and tree structure only; constant line encodings
        return SwingVariant(node_keep=mask_groups(["resist", "stabres", "flow", "linresp"]), edge_keep=[0, 0, 0, 0, 0])
    if name == "Final-sym":       # symmetric line weights (signed flow removed)
        return SwingVariant(edge_keep=[1, 1, 1, 1, 0])
    if name.startswith("Final-h"):
        return SwingVariant(hidden=int(name[7:]))
    if name == "Final-noJK": return SwingVariant(jk=False)
    if name == "Final-bce": return SwingVariant(loss="bce")
    if name.startswith("Final-reg-"):   # Final-reg-{dropnode,feat,dropedge,token,indicator}
        return SwingVariant(reg=name[10:])
    if name == "GINE+enc+line": return EdgeAwareGNN("GINE")
    if name == "GINE+topo":   # topological encodings only, as in Final-noOP
        return EdgeAwareGNN("GINE", node_keep=mask_groups(["stabres", "flow", "linresp"]), edge_keep=[0, 0, 1, 0, 0])
    if name == "TransformerConv+enc+line": return EdgeAwareGNN("TransformerConv")
    if name == "GraphCON+enc": return GraphCONEnc()
    if name == "GRAND+enc": return GRANDEnc()
    if name == "DBGNN+enc+line": return DBGNNEnc()
    if name == "DBGNN+topo": return DBGNNEnc(node_keep=mask_groups(["stabres", "flow", "linresp"]), edge_keep=[0, 0, 1, 0, 0])
    return None
