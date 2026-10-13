"""Swing layer of SwingGNN, generic GNN baselines and re-implemented published baselines."""
import torch, torch.nn as nn, torch.nn.functional as F
import torch_geometric.nn as pyg
from torch_geometric.utils import scatter, degree

PHYS_DIM = 37
INT_DIM = 32
EDGE_DIM = 5


class ZooGNN(nn.Module):
    """Generic encoder -> L conv layers (ReLU, residual where shapes allow) -> linear head -> sigmoid.
    Standard input as in Nauck et al.: injected power P only (x = P), homogeneous lines."""
    def __init__(self, conv, in_dim=1, hidden=32, layers=3, use_phys=False, use_edge=False):
        super().__init__()
        self.conv_name, self.use_phys, self.use_edge = conv, use_phys, use_edge
        self.enc = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList()
        h = hidden
        for i in range(layers):
            self.convs.append(make_conv(conv, h, h, i))
        self.norms = nn.ModuleList([nn.BatchNorm1d(h) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.x0 = None

    def forward(self, data):
        x = (data.xi if self.use_phys == "int" else data.xf) if self.use_phys else data.xp
        x = F.relu(self.enc(x)); x0 = x
        ei = data.edge_index
        for i, conv in enumerate(self.convs):
            if self.conv_name == "GCNII":
                h = conv(x, x0, ei)
            elif self.conv_name in ("PNA",):
                h = conv(x, ei)
            else:
                h = conv(x, ei)
            h = F.relu(self.norms[i](h))
            x = x + h  # residual
        return torch.sigmoid(self.head(x)).squeeze(-1)


PNA_DEG = None


def make_conv(name, i, o, layer_idx):
    if name == "GCN": return pyg.GCNConv(i, o)
    if name == "GAT": return pyg.GATConv(i, o // 4, heads=4)
    if name == "GATv2": return pyg.GATv2Conv(i, o // 4, heads=4)
    if name == "GIN": return pyg.GINConv(nn.Sequential(nn.Linear(i, o), nn.ReLU(), nn.Linear(o, o)))
    if name == "SAGE": return pyg.SAGEConv(i, o)
    if name == "ARMA": return pyg.ARMAConv(i, o, num_stacks=3, num_layers=4, shared_weights=True, dropout=0.25)
    if name == "TAG": return pyg.TAGConv(i, o, K=3)
    if name == "Cheb": return pyg.ChebConv(i, o, K=3)
    if name == "SGC": return pyg.SGConv(i, o, K=2)
    if name == "APPNP": return APPNPWrap(i, o)
    if name == "GCNII": return pyg.GCN2Conv(o, alpha=0.1, theta=0.5, layer=layer_idx + 1)
    if name == "GraphConv": return pyg.GraphConv(i, o)
    if name == "ResGatedGCN": return pyg.ResGatedGraphConv(i, o)
    if name == "GEN": return pyg.GENConv(i, o, aggr="softmax", t=1.0, learn_t=True, num_layers=2, norm="layer")
    if name == "Transformer": return pyg.TransformerConv(i, o // 4, heads=4)
    if name == "PNA": return pyg.PNAConv(i, o, aggregators=["mean", "min", "max", "std"], scalers=["identity", "amplification", "attenuation"], deg=PNA_DEG)
    if name == "LEConv": return pyg.LEConv(i, o)
    if name == "FiLM": return pyg.FiLMConv(i, o)
    raise ValueError(name)


class APPNPWrap(nn.Module):
    def __init__(self, i, o):
        super().__init__(); self.lin = nn.Linear(i, o); self.prop = pyg.APPNP(K=10, alpha=0.1)

    def forward(self, x, ei):
        return self.prop(self.lin(x), ei)


# --------------------------------------------------------------------------------------------
# Official baselines (Nauck et al. companion code, re-implemented with identical layer settings)
class TAGNetOfficial(nn.Module):
    """TAGNet_ray config from train_small_TAG.py: TAGConv 1->20->20->1, K=3, BatchNorm, ReLU, ReLU, None, sigmoid."""
    def __init__(self):
        super().__init__()
        ch = [1, 20, 20, 1]
        self.convs = nn.ModuleList([pyg.TAGConv(ch[i], ch[i + 1], K=3) for i in range(3)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(ch[i + 1]) for i in range(3)])

    def forward(self, data):
        x = data.xp; ew = torch.full((data.edge_index.shape[1],), 9.0)
        for i in range(3):
            x = self.bns[i](self.convs[i](x, data.edge_index, ew))
            if i < 2: x = F.relu(x)
        return torch.sigmoid(x).squeeze(-1)


class ArmaNetBench(nn.Module):
    """ArmaNet_bench (Nauck et al. NJP 2022): ARMA(1->16, stacks 3, layers 4) + BN + ReLU + dropout + ARMA(16->1) + sigmoid."""
    def __init__(self):
        super().__init__()
        self.c1 = pyg.ARMAConv(1, 16, num_stacks=3, num_layers=4, shared_weights=True, dropout=0.25)
        self.bn = nn.BatchNorm1d(16)
        self.c2 = pyg.ARMAConv(16, 1, num_stacks=3, num_layers=4, shared_weights=True, dropout=0.25, act=None)

    def forward(self, data):
        ew = torch.full((data.edge_index.shape[1],), 9.0)
        x = F.relu(self.bn(self.c1(data.xp, data.edge_index, ew)))
        x = F.dropout(x, training=self.training)
        return torch.sigmoid(self.c2(x, data.edge_index, ew)).squeeze(-1)


# Dirac-Bianconi GNN (Nauck et al., GRaM Workshop, PMLR 251, 2024), official LinDBLayer re-implemented without torch_scatter
class LinDBLayer(nn.Module):
    def __init__(self, nc, ec, dn=0.0, de=0.0, delta=0.01):
        super().__init__()
        self.W_ne = nn.Parameter(delta * torch.randn(ec, nc)); self.W_en = nn.Parameter(delta * torch.randn(nc, ec))
        self.beta_e = nn.Parameter(delta * torch.eye(ec)); self.beta_n = nn.Parameter(-delta * torch.eye(nc))
        self.dn, self.de = nn.Dropout(dn), nn.Dropout(de)

    def forward(self, x, ei, e):
        vi, vj = x[ei[1]], x[ei[0]]
        e_new = (vi - vj) @ self.W_en + e @ self.beta_e.T + e
        agg = scatter(e, ei[1], dim=0, dim_size=x.size(0), reduce="sum")
        x_new = agg @ self.W_ne + x @ self.beta_n.T + x
        return F.relu(self.dn(x_new)), F.relu(self.de(e_new))


class DBGNN(nn.Module):
    """K layers x T shared-weight steps, skip connections mixing the input back in (paper Sec. 6). Reduced configuration: K=2, T=12, d=32."""
    def __init__(self, hidden=32, K=2, T=12):
        super().__init__()
        self.n_in, self.e_in = nn.Linear(1, hidden), nn.Linear(1, hidden)
        self.layers = nn.ModuleList([LinDBLayer(hidden, hidden, 0.014, 0.0019) for _ in range(K)])
        self.skip_n = nn.Linear(1 + hidden, hidden); self.skip_e = nn.Linear(1 + hidden, hidden)
        self.T = T; self.out = nn.Linear(hidden, 1)

    def forward(self, data):
        xn_in = data.xp; xe_in = torch.ones(data.edge_index.shape[1], 1)
        x, e = self.n_in(xn_in), self.e_in(xe_in)
        for lay in self.layers:
            for _ in range(self.T):
                x, e = lay(x, data.edge_index, e)
            x = self.skip_n(torch.cat([xn_in, x], 1)); e = self.skip_e(torch.cat([xe_in, e], 1))
        return torch.sigmoid(self.out(x)).squeeze(-1)


# --------------------------------------------------------------------------------------------
class SwingLayer(nn.Module):
    """Swing-informed message passing.
    (i) stability-Laplacian diffusion  sum_j w_ij (h_j - h_i),  w_ij = learned positive function of the
        linearisation weight K cos(theta_i*-theta_j*), line loading, and edge effective resistance;
    (ii) edge-gated messages  sigma(g([e_ij,h_i,h_j])) * W h_j  (resistance/loading-aware attention);
    (iii) gated residual update with LayerNorm."""
    def __init__(self, h, edim=EDGE_DIM, rw=False):
        super().__init__()
        self.rw = rw
        self.wnet = nn.Sequential(nn.Linear(edim, h), nn.ReLU(), nn.Linear(h, 1))
        self.gate = nn.Sequential(nn.Linear(edim + 2 * h, h), nn.ReLU(), nn.Linear(h, h))
        self.msg = nn.Linear(h, h)
        self.upd = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Linear(h, h))
        self.norm = nn.LayerNorm(h)

    def forward(self, x, ei, ea):
        src, dst = ei[0], ei[1]
        w = F.softplus(self.wnet(ea))                                        # (E,1)
        diff = scatter(w * (x[src] - x[dst]), dst, dim=0, dim_size=x.size(0), reduce="sum")
        if self.rw:  # random-walk normalisation D_w^-1 L_w (size/degree-transferable)
            diff = diff / (scatter(w, dst, dim=0, dim_size=x.size(0), reduce="sum") + 1e-6)
        g = torch.sigmoid(self.gate(torch.cat([ea, x[dst], x[src]], 1)))
        m = scatter(g * self.msg(x[src]), dst, dim=0, dim_size=x.size(0), reduce="mean")
        return self.norm(x + self.upd(torch.cat([x, diff, m], 1)))


def build(name):
    if name == "TAGNet-official": return TAGNetOfficial()
    if name == "ArmaNet-bench-official": return ArmaNetBench()
    if name == "DBGNN": return DBGNN()
    if name.endswith("+phys"):
        return ZooGNN(name[:-5], in_dim=PHYS_DIM, use_phys=True)
    if name.endswith("+int"):  # generic GNN fed the same size-intensive encodings as SwingGNN
        return ZooGNN(name[:-4], in_dim=INT_DIM, use_phys="int")
    return ZooGNN(name)
