import joblib
import os
import pickle
import networkx as nx
import numpy as np
from hypergraph import Hypergraph


if __name__ == '__main__':

    # '''
    # Dataset, NAME = 'SNEMI3D', 'SNEMI3D-4'
    # Dataset, NAME = 'CREMI2016/A-new', 'CREMI-A-4'
    # Dataset, NAME = 'CREMI2016/B', 'CREMI-B-4'
    Dataset, NAME = 'CREMI2016/C', 'CREMI-C-4'
    # Dataset, NAME = 'NEW-AFF/FIB25', 'FIB25-4'
    print(Dataset)
    pkl_save_path_test = '/home/lizc//2nd-work/' + Dataset + '/test/saved_model_for_4th_work'

    sub_num_node = 40

    uv_ids = joblib.load(pkl_save_path_test + '/uv_ids.pkl')
    hyperedges = joblib.load(pkl_save_path_test + '/hyperedges.pkl')
    pairwise_costs_test = joblib.load(pkl_save_path_test + '/pairwise_costs_test.pkl')
    hyperedge_costs_test = joblib.load(pkl_save_path_test + '/hyperedge_costs_test.pkl')
    # print(pairwise_costs_test.shape, hyperedge_costs_test.shape, type(pairwise_costs_test), type(hyperedge_costs_test))

    edge_list = list(map(tuple, uv_ids))
    pairwise_edge_weights = pairwise_costs_test.tolist()
    # print(edge_list[:10], type(edge_list[0]))
    hyperedge_list = list(map(tuple, hyperedges))
    # hyperedge_list_3 = [hyperedge for hyperedge in hyperedge_list if len(hyperedge) == 3]
    hyperedge_weights = hyperedge_costs_test.tolist()
    # hyperedge_weights_3 = [hyperedge_weights[i] for i in range(len(hyperedge_weights)) if len(hyperedge_list[i]) == 3]
    # print(hyperedge_list[:10], type(hyperedge_list[0]))
    # for h in hyperedge_list_3:
    #     assert len(h) == 3
    for h in hyperedge_list:
        assert len(h) >= 3, len(h) <= 4
    for e in edge_list:
        assert len(e) == 2
    # print(len(set(hyperedge_list)), len(hyperedge_list))
    # edge_weights = pairwise_edge_weights + hyperedge_weights_3
    edge_weights = pairwise_edge_weights + hyperedge_weights

    # HG = Hypergraph(edge_list + hyperedge_list_3, weighted=True, weights=edge_weights)
    HG = Hypergraph(edge_list + hyperedge_list, weighted=True, weights=edge_weights)

    G = nx.Graph()
    weighted_edge_list = [edge + (weight,) for edge, weight in zip(edge_list, pairwise_costs_test.tolist())]
    G.add_weighted_edges_from(weighted_edge_list)

    SHG_list = []
    sample_index = np.random.choice(HG.num_nodes(), 800, replace=False).tolist()
    for j in range(800):
        index = sample_index[j]
        node_dict_1 = nx.single_source_shortest_path_length(G, index, cutoff=1)
        node_dict_2 = nx.single_source_shortest_path_length(G, index, cutoff=2)
        node_dict_3 = nx.single_source_shortest_path_length(G, index, cutoff=3)
        node_dict_4 = nx.single_source_shortest_path_length(G, index, cutoff=4)
        sub_node_list = []
        if len(node_dict_1) >= sub_num_node:
            sub_node_list.append(index)
            node_dict_1_list = [i for i in node_dict_1 if node_dict_1[i] == 1]
            sub_node_list.extend(node_dict_1_list[:(sub_num_node - 1)])
        elif len(node_dict_1) < sub_num_node and len(node_dict_2) >= sub_num_node:
            node_dict_1_list = [i for i in node_dict_1]
            sub_node_list.extend(node_dict_1_list)
            node_dict_2_list = [i for i in node_dict_2 if node_dict_2[i] == 2]
            sub_node_list.extend(node_dict_2_list[:(sub_num_node - len(node_dict_1_list))])
        elif len(node_dict_2) < sub_num_node and len(node_dict_3) >= sub_num_node:
            node_dict_2_list = [i for i in node_dict_2]
            sub_node_list.extend(node_dict_2_list)
            node_dict_3_list = [i for i in node_dict_3 if node_dict_3[i] == 3]
            sub_node_list.extend(node_dict_3_list[:(sub_num_node - len(node_dict_2_list))])
        elif len(node_dict_3) < sub_num_node and len(node_dict_4) >= sub_num_node:
            node_dict_3_list = [i for i in node_dict_3]
            sub_node_list.extend(node_dict_3_list)
            node_dict_4_list = [i for i in node_dict_4 if node_dict_4[i] == 4]
            sub_node_list.extend(node_dict_4_list[:(sub_num_node - len(node_dict_3_list))])
        else:
            print('WARNING.')
        SG = nx.subgraph(G, sub_node_list)
        assert SG.number_of_nodes() == sub_num_node
        SHG = HG.subhypergraph(sub_node_list)
        Label_Encoder = SHG.get_mapping()
        flat_list = []
        lengths = []
        for e in SHG.get_edges():
            flat_list.extend(list(e))
            lengths.append(len(e))
        sub_edge_list_relabel_flat = Label_Encoder.transform(flat_list)
        sub_edge_list_relabel = []
        index = 0
        for l in lengths:
            sub_edge_list_relabel.append(tuple(sub_edge_list_relabel_flat[index: index + l]))
            index += l
        SHG_new = Hypergraph(sub_edge_list_relabel, weighted=True, weights=SHG.get_weights())
        assert min(SHG_new.get_nodes()) == 0
        assert SHG_new.num_nodes() == sub_num_node
        assert SHG_new.num_edges(size=2) == SG.number_of_edges()
        print(SHG_new.num_nodes(), '|', SHG_new.num_edges(), '|', SHG_new.num_edges(size=2), SHG_new.num_edges(size=3), SHG_new.num_edges(size=4))
        SHG_list.append(SHG_new)
    if os.path.exists('../%s' % NAME) is False:
        os.mkdir('../%s' % NAME)
    pickle.dump(SHG_list[:500], open('../%s/train_hgs.pkl' % NAME, 'wb'), protocol=4)
    pickle.dump(SHG_list[500:550], open('../%s/valid_hgs_1.pkl' % NAME, 'wb'), protocol=4)
    pickle.dump(SHG_list[550:600], open('../%s/valid_hgs_2.pkl' % NAME, 'wb'), protocol=4)
    pickle.dump(SHG_list[600:650], open('../%s/test_hgs_1.pkl' % NAME, 'wb'), protocol=4)
    pickle.dump(SHG_list[650:700], open('../%s/test_hgs_2.pkl' % NAME, 'wb'), protocol=4)
    pickle.dump(SHG_list[700:750], open('../%s/test_hgs_3.pkl' % NAME, 'wb'), protocol=4)
    pickle.dump(SHG_list[750:], open('../%s/test_hgs_4.pkl' % NAME, 'wb'), protocol=4)
    # '''

    # hg_original = pickle.load(open('../%s/train_hgs.pkl' % 'SNEMI3D', 'rb'))
    # node_list = hg_original[0].get_nodes()
    # edge_list = hg_original[0].get_edges()
    # print(node_list)
    # print(edge_list)
