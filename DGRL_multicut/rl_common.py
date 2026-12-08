from copy import deepcopy
from cmd_args import cmd_args
import numpy as np
import networkx as nx


class GraphEdgeEnv(object):

    def setup(self, hg_list, hg_original):

        self.hg_list = deepcopy(hg_list)
        self.chg_list = deepcopy(hg_original)
        # print(11111, self.chg_list[0].get_edges())
        for i in range(len(self.chg_list)):
            for j in range(len(self.chg_list[i].get_nodes())):
                self.chg_list[i].set_node_metadata(j, {j})

        self.rewards = [None] * len(self.chg_list)
        self.dones_before = [False] * len(self.chg_list)
        self.dones_after = [False] * len(self.chg_list)
        self.counts_before = 0
        self.counts_after = 0

    def hypergraph_to_graph(self, hypergraph):

        G = nx.Graph()
        has_edge = False

        for edge in hypergraph.get_edges():
            if len(edge) == 2:
                G.add_edge(edge[0], edge[1], weight=hypergraph.get_weight(edge))
                has_edge = True

        if not has_edge:
            assert hypergraph.num_nodes() == 1, hypergraph.num_nodes
            for node in hypergraph.get_nodes():
                G.add_node(node)

        return G

    def step(self, action_lists, train=True):

        picked_edges = action_lists

        for i in range(len(self.chg_list)):
            self.dones_before[i] = self.dones_after[i]

        self.counts_before = self.counts_after

        self.cg_list = []
        for i in range(len(self.chg_list)):

            if self.dones_before[i] is True:
                self.rewards[i] = 0.0
                self.cg_list.append(self.hypergraph_to_graph(self.chg_list[i]))
                continue

            u = min(picked_edges[i])  # node_preserved
            v = max(picked_edges[i])  # node_contracted

            G = self.chg_list[i]
            H = G.copy()

            self.rewards[i] = G.get_weight((u, v))

            incident_edges = G.get_incident_edges(v)
            new_edges = []
            for edge in incident_edges:
                if edge != (u, v) and edge != (v, u):
                    edge = set(edge)
                    edge.remove(v)
                    edge.add(u)
                    edge = tuple(sorted(edge))
                    if edge not in new_edges:
                        new_edges.append(edge)
            new_edges_weights = []
            for edge in new_edges:
                weight = 0.
                edge_2 = set(edge)
                edge_2.remove(u)
                edge_2.add(v)
                if G.check_edge(edge_2):
                    weight += G.get_weight(edge_2)
                edge_3 = set(edge)
                edge_3.add(v)
                if G.check_edge(edge_3):
                    weight += G.get_weight(edge_3)
                new_edges_weights.append(weight)

            v_data_contain = H.get_node_metadata(v)
            for vi in v_data_contain:
                self.hg_list[i].node_label_dict[vi] = u

            for j in range(self.hg_list[i].num_edges):
                hyperedge = self.hg_list[i].to_hypergraphx().get_edges()[j]
                node_label_set = set()
                for k in hyperedge:
                    node_label_set.add(self.hg_list[i].node_label_dict[k])
                if len(node_label_set) == 1:
                    self.hg_list[i].xs[j] = 1.0
                else:
                    self.hg_list[i].xs[j] = 0.0

            # print('remove node #1 into node #2:', v, u)
            H.remove_node(v)

            u_data_contain = H.get_node_metadata(u)
            H.set_node_metadata(u, u_data_contain | v_data_contain)

            H.add_edges(new_edges, weights=new_edges_weights)

            self.chg_list[i] = H

            CG = self.hypergraph_to_graph(H)
            self.cg_list.append(CG)

            binary_edge_weights = [w['weight'] for u, v, w in CG.edges(data=True) if u != v]

            if cmd_args.isDone:
                if len(binary_edge_weights) == 0 or max(binary_edge_weights) <= 0:
                    self.dones_after[i] = True
                    self.counts_after += 1
            else:
                if len(binary_edge_weights) <= 1 or max(binary_edge_weights) <= 0:
                    self.dones_after[i] = True
                    self.counts_after += 1

        if train is True:
            return self.rewards, self.hg_list, self.chg_list, self.cg_list, self.dones_before, self.dones_after, self.counts_before, self.counts_after

        if train is False:
            return self.dones_after, self.counts_after

    def getState(self):

        return self.hg_list, self.chg_list

    def objective(self):

        obj_lists = []
        for i in range(len(self.chg_list)):
            weights_array = np.array(self.chg_list[i].get_weights())
            obj_lists.append(sum(weights_array))

        return obj_lists
