from hypergraph import Hypergraph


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


def f(x):
    y = int(x.num_nodes)
    z = y * 2
    return z


if __name__ == '__main__':

    # import sys
    # print(sys.version)
    # import torch
    # print(torch.__version__)

    H = Hypergraph([(1,3), (4,1), (1,2), (5,6,8,7), (1,2,3)], weighted=True, weights=[1,2,3,4,5], edge_metadata=[{'contain':{1,4}}, {'contain':{2,4}}, {'contain':{2,4,3}}, {'contain':{3,1}}, {'contain':{2,4,6}}])
    # print([H.num_nodes + 3, H.num_edges + 5])
    # z = f(H)
    # print(z)
    print(H.num_nodes())

    assert int(H.num_nodes)
    # print(H.get_edges())
    # print(H.get_incident_edges(1))
    # print(H.get_incident_edges(2))
    # print(H.get_incident_edges(3))
    # print(H.get_incident_edges(4))
    # print(H.get_incident_edges(5))
    # edge = (5,7)
    # if edge == (7,5):
    #     print(1)
    # if edge == (5,7):
    #     print(2)
    #
    # c = []
    # a = np.array([1.,7.,9.])
    # b = sum(a)
    # c.append(b)
    # c.append(b)
    # print(type(c), type(c[0]), c, sum(c), type(sum(c)))

    # for e in H.get_edges():
    #     print(e, type(e))
    # print(H.get_edges(), type(H.get_edges()[0]), len(H.get_edges()))
    # print(H.get_weights(), H.get_weights()[0], len(H.get_weights()), type(H.get_weights()))
    # print(H.get_nodes(), H.get_nodes()[0], len(H.get_nodes()), type(H.get_nodes()), type(H.get_nodes()[0]))
    # a = (3,8,10)
    # for i in range(len(a)):
    #     print(a[i])
    # b = [1, 19, 28]
    # bb = [1,5,9]
    # print([0.0] * sum(bb))

    # a = set()
    # a.add(7)
    # a.add(8)
    # a.add(7)
    # # b = tuple(a)
    # print(a, sorted(a), tuple(sorted(a)))
    # bbb = sum([b[i]-bb[i] for i in range(len(b))])
    # print('bbb', bbb)
    # c = sum(b)
    # print(c, type(c))
    # for e in H:
    #     print(e, type(e))
    # print(H.get_edges(metadata=True))
    #
    # H.remove_node(3)
    # for e in H:
    #     print(e, type(e))
    # print(H.get_edges(metadata=True))
    # print(H.get_edges())

    # G = nx.Graph()
    # G.add_edge(1, 2, weight=6.0)
    # G.add_edge(5, 3, weight=0.0)
    # G.add_edge(2, 4, weight=5.0)
    # G.add_edge(1, 4, weight=1.0)
    # G.add_edge(2, 3, weight=2.0)
    # # G.add_edges_from([(1,2), (1,3), (1,4), (2,3), (2,4), (6,3)])
    # print(G.edges, list(G.edges), G.nodes)
    # print([data for u, v, data in G.edges(data='weight')])
    # print(type(list(G.edges)), type(G.edges()))

    # # y = nx.simple_cycles()
    # # y = nx.cycle_basis(G)
    # y = nx.find_cycle(G)
    # print(y)

    # cycle_list = [(1,2,3), (1,2,3), (4,5,6)]
    # print(set(cycle_list))
    # print(len(set(cycle_list)), len(cycle_list))
    #
    # import torch
    # import torch_geometric
    # # print(torch.__version__)
    # print(torch_geometric.__version__)

    # xs = [None] * 10
    # print(xs)
    # for i in range(10):
    #     xs[i] = i+0.1
    # print(xs)
    #
    # edge_list = [(0,2), (2,3), (3,4)]
    # edge_weights = [7.0, 5.3, 1.9]
    # G = Hypergraph(edge_list, weighted=True, weights=edge_weights)
    # weights = [None] * 3
    # print(weights)
    # for i in range(3):
    #     print(G.get_edges()[i])
    #     weights[i] = G.get_weight(G.get_edges()[i])
    # print(weights)
    # a = torch.LongTensor([[1,2,3],[4,5,6]])
    # b = a.flip(0)
    # print(a,b)
    #
    # from hypergraph import Hypergraph
    # edge_list = [(0,2), (2,1), (0,3), (1,4), (2,3,4), (0,1,2,3)]
    # edge_weights = [0.8, 3.2, 8.1, 9.1, 0.2, 2.9]
    # G_ = Hypergraph(edge_list, weighted=True, weights=edge_weights)
    # # for i in [0,1,2,3,4]:
    # #     G = G_.copy()
    # #     G.remove_node(i)
    # #     print(G.get_edges())
    # #     print(G.get_nodes())
    # G_.add_edge((1,4), weight=10)
    # print(G_.get_weights())

    # import torch
    # num_contracted_g_edges = [4, 0, 2]
    # q_value = torch.zeros((max(num_contracted_g_edges), len(num_contracted_g_edges)))
    # pred_list = []
    # ncge = 0
    # tmp_pred = torch.FloatTensor([[6], [4], [7], [9], [7], [63]])
    # for i in range(len(num_contracted_g_edges)):
    #     ncgei = num_contracted_g_edges[i]
    #     q_value_i = tmp_pred[ncge: ncge + ncgei]
    #     print(q_value_i)
    #     q_value[0: ncgei, i] = q_value_i.view(1, ncgei)
    #     pred_list.append(q_value_i)
    #     ncge += ncgei
    # print(q_value, pred_list, ncge)


    # G = nx.Graph()
    # edge_list = [(0,1),(1,2),(2,0),(3,4),(4,5),(5,6),(6,3),(3,5)]
    # # edge_list = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
    # # edge_list = [(0,1),(1,2),(2,3),(3,4),(4,0),(1,4),(0,2),(0,3)]
    # G.add_edges_from(edge_list)
    # # y = G.edges
    # # print(type(y))
    # # y = G.edges()
    # # print(y)
    # # y = list(y)
    # # print(y, type(y), type(y[0]))
    # cycles = nx.chordless_cycles(G)
    # cycles = [list(c) for c in cycles]
    # print(cycles, type(cycles), type(cycles[0]))

    # for i, c in enumerate(cycles):
    #     print(f'Chordless cycle {i+1}: {c}')

    import math
    # p = [0.9,0.2,0.5]
    # pp = [9, 10]
    # ppp = p + pp
    # print(ppp)
    # p = 0.2
    # pp = math.log((1 - p) / p)
    # print(pp)

