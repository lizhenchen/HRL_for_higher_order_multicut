import torch
import torch.nn as nn
import torch.nn.functional as F
from graph_embedding import HyperGNN
from cmd_args import cmd_args


class QNet(nn.Module):
    def __init__(self):
        super(QNet, self).__init__()
        model = HyperGNN
        if cmd_args.graph_embed_type == 'BiLevel':
            self.hgnn_cg = model(in_channels=1, out_channels=cmd_args.feat_dim, layer_depth=cmd_args.cg_layers)
            self.hgnn_sg = model(in_channels=2, out_channels=cmd_args.feat_dim, layer_depth=cmd_args.sg_layers)
        elif cmd_args.graph_embed_type == 'CHG':
            self.hgnn_cg = model(in_channels=1, out_channels=cmd_args.feat_dim * 2, layer_depth=cmd_args.cg_layers)
        elif cmd_args.graph_embed_type == 'SHG':
            self.hgnn_sg = model(in_channels=2, out_channels=cmd_args.feat_dim * 2, layer_depth=cmd_args.sg_layers)

        self.concat_linear = nn.Linear(cmd_args.feat_dim * 2 + 1, cmd_args.feat_dim)

        self.edges_linear = nn.Linear(cmd_args.feat_dim, cmd_args.feat_dim)
        self.weight_linear = nn.Linear(1, cmd_args.feat_dim)

        self.state_embed_1 = nn.Linear(cmd_args.feat_dim + 1, cmd_args.state_latent_dim)
        self.state_embed_out = nn.Linear(cmd_args.state_latent_dim, 1)

        self.action_embed_1 = nn.Linear(cmd_args.feat_dim * 3 + 1, cmd_args.action_latent_dim)
        self.action_embed_out = nn.Linear(cmd_args.action_latent_dim, 1)

    def SHG_features(self, state_hypergraphs):

        shg_wt, shg_xs, idx = [], [], []
        NUM_NODES, NUM_EDGES = 0, 0

        for i in range(len(state_hypergraphs)):
            shg_wt.extend(state_hypergraphs[i].weights)
            shg_xs.extend(state_hypergraphs[i].xs)
            for j in range(state_hypergraphs[i].num_edges):
                hyperedge = state_hypergraphs[i].to_hypergraphx().get_edges()[j]
                idx.extend([[hyperedge[k] + NUM_NODES, j + NUM_EDGES] for k in range(len(hyperedge))])
            NUM_NODES += state_hypergraphs[i].num_nodes
            NUM_EDGES += state_hypergraphs[i].num_edges

        if cmd_args.ctx == 'gpu':
            shg_edge_feat = torch.cuda.FloatTensor([shg_wt, shg_xs], device=torch.device(cmd_args.cuda)).t()
            shg_node_edge_idx = torch.cuda.LongTensor(idx, device=torch.device(cmd_args.cuda)).t()
        else:
            shg_edge_feat = torch.FloatTensor([shg_wt, shg_xs]).t()
            shg_node_edge_idx = torch.LongTensor(idx).t()

        return shg_edge_feat, shg_node_edge_idx

    def CHG_features(self, contracted_hypergraphs, num_state_hg_nodes):

        chg_wt, idx = [], []
        NUM_NODES, NUM_EDGES = 0, 0

        for i in range(len(contracted_hypergraphs)):
            chg_wt.extend(contracted_hypergraphs[i].get_weights())
            for j in range(len(contracted_hypergraphs[i].get_edges())):
                hyperedge = contracted_hypergraphs[i].get_edges()[j]
                idx.extend([[hyperedge[k] + NUM_NODES, j + NUM_EDGES] for k in range(len(hyperedge))])
            NUM_NODES += num_state_hg_nodes[i]
            NUM_EDGES += len(contracted_hypergraphs[i].get_edges())

        if cmd_args.ctx == 'gpu':
            chg_edge_feat = torch.cuda.FloatTensor([chg_wt], device=torch.device(cmd_args.cuda)).t()
            chg_node_edge_idx = torch.cuda.LongTensor(idx, device=torch.device(cmd_args.cuda)).t()
        else:
            chg_edge_feat = torch.FloatTensor([chg_wt]).t()
            chg_node_edge_idx = torch.LongTensor(idx).t()

        return chg_edge_feat, chg_node_edge_idx

    def CG_features(self, contracted_graphs):

        cg_weight_feat = []
        for k in range(len(contracted_graphs)):
            cg_weight_feat.extend([data for u, v, data in contracted_graphs[k].edges(data='weight')])

        if cmd_args.ctx == 'gpu':
            cg_weight_feat = torch.cuda.FloatTensor(cg_weight_feat, device=torch.device(cmd_args.cuda)).unsqueeze(1)
        else:
            cg_weight_feat = torch.FloatTensor(cg_weight_feat).unsqueeze(1)

        return cg_weight_feat

    def get_matrix_shg2cg_edges(self, state_hypergraphs, contracted_graphs_edges, num_contracted_g_edges, num_state_hg_edges):

        NUM_SHG_HYPEREDGES, NUM_CG_EDGES = 0, 0
        index0, index1, vals = [], [], []
        coeff = 1.0
        num_edge_contains = [0.0] * sum(num_contracted_g_edges)

        for k in range(len(state_hypergraphs)):
            m = 0
            for hyperedge in state_hypergraphs[k].to_hypergraphx().get_edges():
                node_label_set = set()
                for i in hyperedge:
                    node_label_set.add(state_hypergraphs[k].node_label_dict[i])
                if len(node_label_set) == 2:
                    edge = tuple(sorted(node_label_set))
                    index0.append(contracted_graphs_edges[k].index(edge) + NUM_CG_EDGES)
                    index1.append(m + NUM_SHG_HYPEREDGES)
                    vals.append(coeff)
                    num_edge_contains[int(contracted_graphs_edges[k].index(edge) + NUM_CG_EDGES)] += 1.0
                m += 1
            NUM_SHG_HYPEREDGES += num_state_hg_edges[k]
            NUM_CG_EDGES += num_contracted_g_edges[k]

        SHGCG = torch.sparse.FloatTensor(torch.LongTensor([index0, index1]), torch.FloatTensor(vals), torch.Size([sum(num_contracted_g_edges), sum(num_state_hg_edges)]))
        if cmd_args.ctx == 'gpu':
            SHGCG = SHGCG.cuda(cmd_args.cuda)

        num_edge_contains = torch.FloatTensor(num_edge_contains).unsqueeze(1)
        if cmd_args.ctx == 'gpu':
            num_edge_contains = num_edge_contains.cuda(cmd_args.cuda)

        return SHGCG, num_edge_contains

    def get_matrix_chg2cg_edges(self, contracted_hypergraphs, contracted_graphs_edges, num_contracted_g_edges, num_contracted_hg_edges):

        NUM_CHG_HYPEREDGES, NUM_CG_EDGES = 0, 0
        index0, index1, vals = [], [], []
        coeff = 1.0

        for k in range(len(contracted_hypergraphs)):
            m = 0
            for hyperedge in contracted_hypergraphs[k].get_edges():
                if len(hyperedge) == 2:
                    edge = tuple(sorted(hyperedge))
                    index0.append(contracted_graphs_edges[k].index(edge) + NUM_CG_EDGES)
                    index1.append(m + NUM_CHG_HYPEREDGES)
                    vals.append(coeff)
                m += 1
            NUM_CHG_HYPEREDGES += num_contracted_hg_edges[k]
            NUM_CG_EDGES += num_contracted_g_edges[k]

        CHGCG = torch.sparse.FloatTensor(torch.LongTensor([index0, index1]), torch.FloatTensor(vals), torch.Size([sum(num_contracted_g_edges), sum(num_contracted_hg_edges)]))
        if cmd_args.ctx == 'gpu':
            CHGCG = CHGCG.cuda(cmd_args.cuda)

        return CHGCG

    def get_matrix_graph_pooling(self, num_contracted_graph_edges, f='sum'):

        l = sum(num_contracted_graph_edges)
        index0, index1, vals = [], [], []
        start = 0
        num_edges = []

        for i in range(len(num_contracted_graph_edges)):
            for j in range(start, start + num_contracted_graph_edges[i]):
                for k in range(start, start + num_contracted_graph_edges[i]):
                    index0.append(j)
                    index1.append(k)
            if num_contracted_graph_edges[i] != 0:
                if f == 'sum':
                    vals.extend([1.0] * num_contracted_graph_edges[i] * num_contracted_graph_edges[i])
                elif f == 'mean':
                    coeff = 1.0 / num_contracted_graph_edges[i]
                    vals.extend([coeff] * num_contracted_graph_edges[i] * num_contracted_graph_edges[i])
                start += num_contracted_graph_edges[i]
                num_edges.extend([num_contracted_graph_edges[i]] * num_contracted_graph_edges[i])

        MGP = torch.sparse.FloatTensor(torch.LongTensor([index0, index1]), torch.FloatTensor(vals), torch.Size([l, l]))
        if cmd_args.ctx == 'gpu':
            MGP = MGP.cuda(cmd_args.cuda)

        num_edges = torch.FloatTensor(num_edges).unsqueeze(1)
        if cmd_args.ctx == 'gpu':
            num_edges = num_edges.cuda(cmd_args.cuda)

        return MGP, num_edges

    def forward(self, state_hypergraphs, contracted_hypergraphs, contracted_graphs):

        # num_contracted_g_nodes = [len(contracted_graphs[k]) for k in range(len(contracted_graphs))]
        num_contracted_g_edges = [len(contracted_graphs[k].edges) for k in range(len(contracted_graphs))]
        cg_edges = []
        for i in range(len(contracted_graphs)):
            edge_list = list(contracted_graphs[i].edges())
            edge_list = [(min(edge[0], edge[1]), max(edge[0], edge[1])) for edge in edge_list]
            cg_edges.append(edge_list)

        num_state_hg_nodes = [state_hypergraphs[k].num_nodes for k in range(len(state_hypergraphs))]
        num_state_hg_edges = [state_hypergraphs[k].num_edges for k in range(len(state_hypergraphs))]
        # print(num_state_hg_nodes, num_state_hg_edges)
        # num_contracted_hg_nodes = [len(contracted_hypergraphs[k].get_nodes()) for k in range(len(contracted_hypergraphs))]
        num_contracted_hg_edges = [len(contracted_hypergraphs[k].get_edges()) for k in range(len(contracted_hypergraphs))]
        # assert sum([abs(num_contracted_g_nodes[i] - num_contracted_hg_nodes[i]) for i in range(len(num_contracted_g_nodes))]) == 0, [num_contracted_g_nodes, num_contracted_hg_nodes]  # (0, 1) should be allowed but an error will be reported!

        if cmd_args.ctx == 'gpu':
            q_value = torch.zeros((max(num_contracted_g_edges), len(contracted_hypergraphs)), device=torch.device(cmd_args.cuda))
        else:
            q_value = torch.zeros((max(num_contracted_g_edges), len(contracted_hypergraphs)))

        shg_edge_feat, shg_node_edge_idx = self.SHG_features(state_hypergraphs)
        chg_edge_feat, chg_node_edge_idx = self.CHG_features(contracted_hypergraphs, num_state_hg_nodes)
        cg_weight_feat = self.CG_features(contracted_graphs)

        SHGCG, num_edge_contains = self.get_matrix_shg2cg_edges(state_hypergraphs, cg_edges, num_contracted_g_edges, num_state_hg_edges)
        CHGCG = self.get_matrix_chg2cg_edges(contracted_hypergraphs, cg_edges, num_contracted_g_edges, num_contracted_hg_edges)

        if cmd_args.graph_embed_type == 'BiLevel':
            tmp_embed_shg = self.hgnn_sg(shg_edge_feat, shg_node_edge_idx, sum(num_state_hg_nodes))
            tmp_embed_s = torch.mm(SHGCG, tmp_embed_shg)
            tmp_embed_chg = self.hgnn_cg(chg_edge_feat, chg_node_edge_idx, sum(num_state_hg_nodes))
            tmp_embed_c = torch.mm(CHGCG, tmp_embed_chg)
            tmp_embed = torch.cat((tmp_embed_c, tmp_embed_s, num_edge_contains), dim=1)
        elif cmd_args.graph_embed_type == 'CHG':
            tmp_embed_chg = self.hgnn_cg(chg_edge_feat, chg_node_edge_idx, sum(num_state_hg_nodes))
            tmp_embed_c = torch.mm(CHGCG, tmp_embed_chg)
            tmp_embed = torch.cat((tmp_embed_c, num_edge_contains), dim=1)
        elif cmd_args.graph_embed_type == 'SHG':
            tmp_embed_shg = self.hgnn_sg(shg_edge_feat, shg_node_edge_idx, sum(num_state_hg_nodes))
            tmp_embed_s = torch.mm(SHGCG, tmp_embed_shg)
            tmp_embed = torch.cat((tmp_embed_s, num_edge_contains), dim=1)

        tmp_embed = self.concat_linear(tmp_embed)

        # state
        MGP_sum, num_edges = self.get_matrix_graph_pooling(num_contracted_g_edges, f='sum')
        tmp_graph_embed = torch.mm(MGP_sum, tmp_embed)
        tmp_graph_embed = torch.cat((tmp_graph_embed, num_edges), dim=1)
        tmp_graph_embed = F.relu(tmp_graph_embed)

        # action
        edges_part = self.edges_linear(tmp_embed)
        weight_part = self.weight_linear(cg_weight_feat)
        tmp_embed = torch.cat((edges_part, weight_part), dim=1)
        tmp_embed = F.relu(tmp_embed)

        v_embed = F.relu(self.state_embed_1(tmp_graph_embed))
        v_value = self.state_embed_out(v_embed)

        assert cmd_args.isDueling is True
        action_embed = torch.cat((tmp_embed, tmp_graph_embed), dim=1)  # torch.Size([291, 128])
        action_embed = F.relu(self.action_embed_1(action_embed))  # torch.Size([291, 32])
        adv_value = self.action_embed_out(action_embed)  # torch.Size([291, 1])

        MGP_mean, _ = self.get_matrix_graph_pooling(num_contracted_g_edges, f='mean')
        adv_mean = torch.mm(MGP_mean, adv_value)
        tmp_pred = v_value + adv_value - adv_mean

        pred_list = []
        ncge = 0
        for i in range(len(num_contracted_g_edges)):
            ncgei = num_contracted_g_edges[i]
            q_value_i = tmp_pred[ncge: ncge + ncgei]
            q_value[0: ncgei, i] = q_value_i.view(1, ncgei)
            pred_list.append(q_value_i)
            ncge += ncgei

        return pred_list, q_value
