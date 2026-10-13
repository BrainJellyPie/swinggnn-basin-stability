"""Exact re-arrangement of SwingLayer.forward (same parameters, same function): the first layer of the edge gate MLP
acting on [e_ij, h_i, h_j] is split into node-level products that are gathered per edge (fewer FLOPs, identical maths)."""
import torch, torch.nn.functional as F
from torch_geometric.utils import scatter
import models as M

def fast_forward(self, x, ei, ea):
    src, dst = ei[0], ei[1]
    w = F.softplus(self.wnet(ea))
    diff = scatter(w * (x[src] - x[dst]), dst, dim=0, dim_size=x.size(0), reduce="sum")
    if self.rw:
        diff = diff / (scatter(w, dst, dim=0, dim_size=x.size(0), reduce="sum") + 1e-6)
    l1 = self.gate[0]; e = ea.size(1); h = x.size(1)
    W = l1.weight
    xd = x @ W[:, e:e + h].T; xs = x @ W[:, e + h:].T
    pre = F.linear(ea, W[:, :e], l1.bias) + xd[dst] + xs[src]
    g = torch.sigmoid(self.gate[2](F.relu(pre)))
    m = scatter(g * self.msg(x)[src], dst, dim=0, dim_size=x.size(0), reduce="mean")
    return self.norm(x + self.upd(torch.cat([x, diff, m], 1)))

ORIG = M.SwingLayer.forward
def enable():
    M.SwingLayer.forward = fast_forward
