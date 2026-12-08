import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from cmd_args import cmd_args


class HG(object):

    def __init__(self, hg):
        self.hg = hg
        self.num_nodes = len(hg.get_nodes())
        self.num_edges = len(hg.get_edges())

        self.weights = [None] * self.num_edges
        for i in range(self.num_edges):
            self.weights[i] = self.hg.get_weight(self.hg.get_edges()[i])

        self.xs = [None] * self.num_edges
        for i in range(self.num_edges):
            self.xs[i] = 0.0

        self.node_label_dict = {}
        for i in range(self.num_nodes):
            self.node_label_dict[i] = i  # dict: node_idx (SHG) --> node_idx (CHG)

    def to_hypergraphx(self):

        return self.hg


class HyperGNN(MessagePassing):

    def __init__(self, in_channels, out_channels, layer_depth):
        super().__init__(aggr='add', flow='source_to_target')

        self.out_channels = out_channels
        self.layer_depth = layer_depth

        self.edge_lin = nn.Linear(in_channels, out_channels, bias=True)

        # self.e2n_1 = nn.Sequential(nn.Linear(out_channels, out_channels, bias=False), nn.ReLU(inplace=True))
        self.e2n_1a = nn.Linear(out_channels, out_channels, bias=True)
        self.e2n_1b = nn.Linear(out_channels, out_channels, bias=True)
        self.e2n_1c = nn.ReLU(inplace=True)
        self.n2e_1a = nn.Linear(out_channels, out_channels, bias=True)
        self.n2e_1b = nn.Linear(out_channels, out_channels, bias=True)
        self.n2e_1c = nn.ReLU(inplace=True)
        if self.layer_depth >= 2:
            self.e2n_2a = nn.Linear(out_channels, out_channels, bias=True)
            self.e2n_2b = nn.Linear(out_channels, out_channels, bias=True)
            self.e2n_2c = nn.ReLU(inplace=True)
            self.n2e_2a = nn.Linear(out_channels, out_channels, bias=True)
            self.n2e_2b = nn.Linear(out_channels, out_channels, bias=True)
            self.n2e_2c = nn.ReLU(inplace=True)
            if self.layer_depth >= 3:
                self.e2n_3a = nn.Linear(out_channels, out_channels, bias=True)
                self.e2n_3b = nn.Linear(out_channels, out_channels, bias=True)
                self.e2n_3c = nn.ReLU(inplace=True)
                self.n2e_3a = nn.Linear(out_channels, out_channels, bias=True)
                self.n2e_3b = nn.Linear(out_channels, out_channels, bias=True)
                self.n2e_3c = nn.ReLU(inplace=True)
                if self.layer_depth == 4:
                    self.e2n_4a = nn.Linear(out_channels, out_channels, bias=True)
                    self.e2n_4b = nn.Linear(out_channels, out_channels, bias=True)
                    self.e2n_4c = nn.ReLU(inplace=True)
                    self.n2e_4a = nn.Linear(out_channels, out_channels, bias=True)
                    self.n2e_4b = nn.Linear(out_channels, out_channels, bias=True)
                    self.n2e_4c = nn.ReLU(inplace=True)

    def forward(self, x, node_edge_index, num_nodes):
        """
        x: [num_edges, in_channels]
        node_edge_index: [2, num_connections] - bipartite (node_idx, hyperedge_idx)
        num_nodes: int
        """
        # row, col = edge_index  # row: nodes, col: hyperedges
        row_col = node_edge_index
        col_row = node_edge_index.flip(dims=[0])

        hyperedge_feat = self.edge_lin(x)
        if cmd_args.ctx == 'gpu':
            node_feat = torch.zeros((num_nodes, self.out_channels), device=torch.device(cmd_args.cuda))
        else:
            node_feat = torch.zeros((num_nodes, self.out_channels))

        node_feat_aggr = self.propagate(edge_index=col_row, x=hyperedge_feat, size=(x.size(0), num_nodes))
        # print(x.size(0), num_nodes)  # 2886 200
        node_feat = self.e2n_1c(self.e2n_1a(node_feat) + self.e2n_1b(node_feat_aggr))
        hyperedge_feat_aggr = self.propagate(edge_index=row_col, x=node_feat, size=(num_nodes, x.size(0)))
        hyperedge_feat = self.n2e_1c(self.n2e_1a(hyperedge_feat) + self.n2e_1b(hyperedge_feat_aggr))
        if self.layer_depth >= 2:
            node_feat_aggr = self.propagate(edge_index=col_row, x=hyperedge_feat, size=(x.size(0), num_nodes))
            node_feat = self.e2n_2c(self.e2n_2a(node_feat) + self.e2n_2b(node_feat_aggr))
            hyperedge_feat_aggr = self.propagate(edge_index=row_col, x=node_feat, size=(num_nodes, x.size(0)))
            hyperedge_feat = self.n2e_2c(self.n2e_2a(hyperedge_feat) + self.n2e_2b(hyperedge_feat_aggr))
            if self.layer_depth >= 3:
                node_feat_aggr = self.propagate(edge_index=col_row, x=hyperedge_feat, size=(x.size(0), num_nodes))
                node_feat = self.e2n_3c(self.e2n_3a(node_feat) + self.e2n_3b(node_feat_aggr))
                hyperedge_feat_aggr = self.propagate(edge_index=row_col, x=node_feat, size=(num_nodes, x.size(0)))
                hyperedge_feat = self.n2e_3c(self.n2e_3a(hyperedge_feat) + self.n2e_3b(hyperedge_feat_aggr))
                if self.layer_depth == 4:
                    node_feat_aggr = self.propagate(edge_index=col_row, x=hyperedge_feat, size=(x.size(0), num_nodes))
                    node_feat = self.e2n_4c(self.e2n_4a(node_feat) + self.e2n_4b(node_feat_aggr))
                    hyperedge_feat_aggr = self.propagate(edge_index=row_col, x=node_feat, size=(num_nodes, x.size(0)))
                    hyperedge_feat = self.n2e_4c(self.n2e_4a(hyperedge_feat) + self.n2e_4b(hyperedge_feat_aggr))

        return hyperedge_feat

    def message(self, x_j):

        return x_j
