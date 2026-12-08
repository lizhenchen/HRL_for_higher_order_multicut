import networkx as nx
import random
import math
import numpy as np
import itertools
from hypergraph import Hypergraph
from graph_embedding import HG
from cmd_args import cmd_args


def is_chordless_cycle(G, cycle):

    n = len(cycle)
    for i in range(n):
        u = cycle[i]
        for j in range(i + 2, i + n - 1):
            v = cycle[j % n]
            if G.has_edge(u, v):
                return False

    return True


def find_chordless_cycles(G):

    chordless_cycles = set()

    def dfs(current, start, path, visited):
        for neighbor in G.neighbors(current):
            if neighbor == start and len(path) >= 3:
                cycle = path[:]
                cycle_sorted = tuple(sorted(cycle))
                if cycle_sorted not in chordless_cycles and is_chordless_cycle(G, cycle):
                    chordless_cycles.add(cycle_sorted)
            elif neighbor not in visited:
                dfs(neighbor, start, path + [neighbor], visited | {neighbor})

    for node in G.nodes:
        dfs(node, node, [node], {node})

    return [list(c) for c in chordless_cycles]


def Random_Graph(num_nodes):

    if cmd_args.graph_form == 'er':
        edges = itertools.combinations(range(num_nodes), 2)
        G = nx.Graph()
        G.add_nodes_from(range(num_nodes))
        for e in edges:
            if np.random.uniform() < cmd_args.ER_edge_rate:
                G.add_edge(*e)
        ncc = nx.number_connected_components(G)
        if ncc > 1:
            cc_list = []
            cc = nx.connected_components(G)
            for i in cc:
                cc_list.append(i)
            for j in range(ncc-1):
                u = random.choice(tuple(cc_list[j]))
                v = random.choice(tuple(cc_list[j+1]))
                G.add_edge(u, v)
        assert nx.number_connected_components(G) == 1
    elif cmd_args.graph_form == 'ba':
        G = nx.random_graphs.barabasi_albert_graph(num_nodes, 2, seed=np.random)
    elif cmd_args.graph_form == 'ws':
        G = nx.random_graphs.connected_watts_strogatz_graph(num_nodes, 4, 0.2, tries=500, seed=None)
    # print(G.number_of_edges())
    # pos = nx.kamada_kawai_layout(G)
    # nx.draw(G, pos, with_labels=True, node_color=[[.7, .7, .7]])
    edge_list = list(G.edges())
    assert len(set(edge_list)) == len(edge_list)
    cycles = list(nx.chordless_cycles(G))
    cycle_list_3 = [tuple(c) for c in cycles if len(tuple(c)) == 3]
    cycle_list_4 = [tuple(c) for c in cycles if len(tuple(c)) == 4]
    # cycle_list_5 = [tuple(c) for c in cycles if len(tuple(c)) == 5]
    # cycle_list_6_ = [tuple(c) for c in cycles if len(tuple(c)) >= 6]
    # print(len(edge_list), len(cycle_list_3), len(cycle_list_4), len(cycle_list_5), len(cycle_list_6_))
    cycle_list = cycle_list_3 + cycle_list_4
    assert len(set(cycle_list)) == len(cycle_list)
    # assert min([len(cycle) for cycle in cycle_list]) > 2
    edge_weights = []
    if cmd_args.edge_weight == 'log':
        for i in range(len(edge_list) + len(cycle_list)):
            p = random.uniform(0.001, 0.999)
            edge_weights.append(math.log((1 - p) / p))
    elif cmd_args.edge_weight == 'uniform':
        for i in range(len(edge_list) + len(cycle_list)):
            p = random.uniform(-1.0, 1.0)
            edge_weights.append(p)
    G = Hypergraph(edge_list + cycle_list, weighted=True, weights=edge_weights)
    # G = Hypergraph(edge_list, weighted=True, weights=edge_weights)

    return G


def Generate_dataset(N, NUM_NODES):

    out = []
    for i in range(N):
        G = Random_Graph(NUM_NODES)
        out.append(G)

    return out


def load_graphs(graph_lists):

    hg_list_original = graph_lists
    hg_list = [HG(graph_lists[j]) for j in range(len(graph_lists))]

    return hg_list, hg_list_original


if __name__ == '__main__':

    # graphs = Generate_dataset(500, 60)

    import pickle

    # ORIGINAL = 'WS-60'
    # # ORIGINAL = 'BA40-BL33'
    # hg_original = pickle.load(open('../%s/train_hgs.pkl' % ORIGINAL, 'rb'))
    # num_2 = []
    # num_3 = []
    # num_4 = []
    # num_total = []
    # for hg in hg_original:
    #     num_2.append(hg.num_edges(size=2))
    #     num_3.append(hg.num_edges(size=3))
    #     num_4.append(hg.num_edges(size=4))
    #     num_total.append(hg.num_edges())
    #     assert hg.num_edges(size=2) + hg.num_edges(size=3) + hg.num_edges(size=4) == hg.num_edges()
    # average_num_2 = sum(num_2) / len(num_2)
    # average_num_3 = sum(num_3) / len(num_3)
    # average_num_4 = sum(num_4) / len(num_4)
    # average_num_total = sum(num_total) / len(num_total)
    # print('2/3/4:', average_num_2, average_num_3, average_num_4)
    # print('2/3+4/2+3+4:', average_num_2, average_num_3 + average_num_4, average_num_total)

    # ORIGINAL = 'BA-20'
    # ORIGINAL = 'BA-40'
    # ORIGINAL = 'BA-60-20000'
    # ORIGINAL = 'ER-20-0175'
    # ORIGINAL = 'ER-40'
    # ORIGINAL = 'ER-60-0125-20000'
    # ORIGINAL = 'WS-20'
    # ORIGINAL = 'WS-40'
    ORIGINAL = 'WS-60-20000'
    g_original = pickle.load(open('/home/lizc/bigstore_3dian4/1st-work/%s/train_nx_graphs.pkl' % ORIGINAL, 'rb'))
    num_2 = []
    for g in g_original:
        num_2.append(len(g.edges))
    average_num_2 = sum(num_2) / len(num_2)
    print('2:', average_num_2)



    # G = nx.Graph()
    # G.add_edges_from([(0,1), (1,2), (2,3), (0,3)])
    # edge_list = list(G.edges())
    # cycles = list(nx.chordless_cycles(G))
    # cycle_list = [tuple(c) for c in cycles]
    # print(cycle_list)
    # cycle_list_3 = [tuple(c) for c in cycles if len(tuple(c)) == 3]
    # cycle_list_4 = [tuple(c) for c in cycles if len(tuple(c)) == 4]
    # cycle_list_5_ = [tuple(c) for c in cycles if len(tuple(c)) >= 5]
    # print(cycle_list_3, cycle_list_4, cycle_list_5_)
    # print(len(edge_list), len(cycle_list_3), len(cycle_list_4), len(cycle_list_5_))
