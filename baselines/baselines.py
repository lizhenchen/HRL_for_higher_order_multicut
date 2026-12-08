import pickle
from copy import deepcopy
import csv
import time


class HigherOrderMulticutEnv():

    def __init__(self, hg_original):

        self.chg = deepcopy(hg_original)
        for i in range(len(self.chg.get_nodes())):
            self.chg.set_node_metadata(i, {i})

    def best(self):

        w_all = sum(self.chg.get_weights())

        clusters = []
        num_cluster = 0
        for i in self.chg.get_nodes():
            quality = []
            quality_max = -1e5
            for k in range(num_cluster):
                quality_k_list = []
                sub_ = self.chg.subhypergraph(list(clusters[k])+[i])
                assert len(set(list(clusters[k])+[i])) == len(list(clusters[k])) + 1
                incident_edges = sub_.get_incident_edges(i)
                for j in clusters[k]:
                    if self.chg.check_edge((i, j)):
                        q = 0
                        for edge in incident_edges:
                            if j in edge:
                                q += self.chg.get_weight(edge)
                        quality_k_list.append(q)
                if len(quality_k_list) != 0:
                    quality_k = max(quality_k_list)
                    quality.append(quality_k)
                else:
                    quality.append(-1e5)
            if len(quality) != 0:
                quality_max = max(quality)
            if quality_max > 0:
                k_max = quality.index(quality_max)
                clusters[k_max] = clusters[k_max] | {i}
            else:
                clusters.append({i})
                num_cluster += 1

        w_inside = 0
        for k in range(len(clusters)):
            sub = self.chg.subhypergraph(list(clusters[k]))
            w_inside += sum(sub.get_weights())

        object_fun = w_all - w_inside
        # print(w_all, w_inside)

        return object_fun

    def first(self):

        w_all = sum(self.chg.get_weights())

        clusters = []
        num_cluster = 0
        for i in self.chg.get_nodes():
            quality = []
            quality_max = -1e5
            for k in range(num_cluster):
                quality_k_list = []
                sub_ = self.chg.subhypergraph(list(clusters[k])+[i])
                incident_edges = sub_.get_incident_edges(i)
                for j in clusters[k]:
                    if self.chg.check_edge((i, j)):
                        q = 0
                        for edge in incident_edges:
                            if j in edge:
                                q += self.chg.get_weight(edge)
                        if q > 0:
                            quality_k_list.append(j)
                if len(quality_k_list) != 0:
                    quality_k = max(quality_k_list)
                    quality.append(quality_k)
                else:
                    quality.append(-1e5)
            if len(quality) != 0:
                quality_max = max(quality)
            if quality_max > 0:
                k_max = quality.index(quality_max)
                clusters[k_max] = clusters[k_max] | {i}
            else:
                clusters.append({i})
                num_cluster += 1

        w_inside = 0
        for k in range(len(clusters)):
            sub = self.chg.subhypergraph(list(clusters[k]))
            w_inside += sum(sub.get_weights())

        object_fun = w_all - w_inside

        return object_fun

    def vote(self):

        w_all = sum(self.chg.get_weights())

        clusters = []
        num_cluster = 0
        for i in self.chg.get_nodes():
            quality = []
            quality_max = -1e5
            for k in range(num_cluster):
                quality_k = 0
                sub_ = self.chg.subhypergraph(list(clusters[k])+[i])
                incident_edges = sub_.get_incident_edges(i)
                for edge in incident_edges:
                    quality_k += self.chg.get_weight(edge)
                if len(incident_edges) != 0:
                    quality.append(quality_k)
                else:
                    quality.append(-1e5)
            if len(quality) != 0:
                quality_max = max(quality)
            if quality_max > 0:
                k_max = quality.index(quality_max)
                clusters[k_max] = clusters[k_max] | {i}
            else:
                clusters.append({i})
                num_cluster += 1

        w_inside = 0
        for k in range(len(clusters)):
            sub = self.chg.subhypergraph(list(clusters[k]))
            w_inside += sum(sub.get_weights())

        object_fun = w_all - w_inside

        return object_fun

    def pivot(self):

        clusters = []
        clustered_all = set()
        for i in self.chg.get_nodes():
            if i not in clustered_all:
                cluster_part = set()
                for j in range(i + 1, self.chg.num_nodes()):
                    if self.chg.check_edge((i, j)) and (j not in clustered_all):
                        if self.chg.get_weight((i, j)) > 0:
                            cluster_part = cluster_part | {j}
                clusters.append({i} | cluster_part)
            clustered_all = clustered_all | (clusters[-1])

        w_inside = 0
        for k in range(len(clusters)):
            sub = self.chg.subhypergraph(list(clusters[k]))
            w_inside += sum(sub.get_weights())
        w_all = sum(self.chg.get_weights())
        object_fun = w_all - w_inside

        return object_fun

    def gaec(self):

        num_nodes = self.chg.num_nodes()
        for t in range(num_nodes - 1):
            edges = self.chg.get_edges(size=2)
            if len(edges) == 0:
                break
            weights = self.chg.get_weights(size=2)
            max_weight = max(weights)
            if max_weight <= 0.:
                break
            max_weight_index = weights.index(max_weight)
            u, v = edges[max_weight_index][0], edges[max_weight_index][1]

            incident_edges = self.chg.get_incident_edges(v)
            new_edges = []
            for edge in incident_edges:
                if edge != (u, v) and edge != (v, u):
                    edge = set(edge)
                    edge.remove(v)
                    edge.add(u)
                    edge = tuple(sorted(edge))
                    if edge not in new_edges:
                        new_edges.append(edge)
            new_edges_add_weights = []
            for edge in new_edges:
                weight = 0.
                edge_2 = set(edge)
                edge_2.remove(u)
                edge_2.add(v)
                if self.chg.check_edge(edge_2):
                    weight += self.chg.get_weight(edge_2)
                edge_3 = set(edge)
                edge_3.add(v)
                if self.chg.check_edge(edge_3):
                    weight += self.chg.get_weight(edge_3)
                new_edges_add_weights.append(weight)
            self.chg.remove_node(v)
            self.chg.add_edges(new_edges, weights=new_edges_add_weights)

        object_fun = sum(self.chg.get_weights())

        return object_fun

    def gf(self):

        edges = self.chg.get_edges(size=2)
        original_weights = self.chg.get_weights(size=2)
        abs_original = [abs(i) for i in original_weights]
        sorted_abs = sorted(abs_original, reverse=True)
        for e in edges:
            self.chg.set_edge_metadata(e, False)

        for i in range(len(sorted_abs)):
            if self.chg.num_edges(size=2) == 0:
                break
            fix = []
            for e in self.chg.get_edges(size=2):
                fix.append(self.chg.get_edge_metadata(e))
            # print(fix)
            if sum(fix) == len(fix):
                break
            edge_index = abs_original.index(sorted_abs[i])
            abs_original[edge_index] = 1e9
            edge_weight = original_weights[edge_index]
            u_, v_ = edges[edge_index][0], edges[edge_index][1]
            d = {}
            for j in self.chg.get_nodes():
                contains = self.chg.get_node_metadata(j)
                for k in contains:
                    d[k] = j
            u, v = d[u_], d[v_]
            assert u_ in self.chg.get_node_metadata(u)
            assert v_ in self.chg.get_node_metadata(v)
            if u == v:
                continue
            if self.chg.get_edge_metadata((u, v)) is True:
                continue

            if edge_weight > 0:
                H = self.chg.copy()
                incident_edges = H.get_incident_edges(v)
                new_edges = []
                for edge in incident_edges:
                    if edge != (u, v) and edge != (v, u):
                        edge = set(edge)
                        edge.remove(v)
                        edge.add(u)
                        edge = tuple(sorted(edge))
                        if edge not in new_edges:
                            new_edges.append(edge)
                new_edges_add_weights = []
                for edge in new_edges:
                    weight = 0.
                    edge_2 = set(edge)
                    edge_2.remove(u)
                    edge_2.add(v)
                    if H.check_edge(edge_2):
                        weight += H.get_weight(edge_2)
                    edge_3 = set(edge)
                    edge_3.add(v)
                    if H.check_edge(edge_3):
                        weight += H.get_weight(edge_3)
                    new_edges_add_weights.append(weight)

                v_data_contain = H.get_node_metadata(v)
                H.remove_node(v)
                u_data_contain = H.get_node_metadata(u)
                H.set_node_metadata(u, u_data_contain | v_data_contain)

                H.add_edges(new_edges, weights=new_edges_add_weights)
                for e_u in new_edges:
                    if len(e_u) == 2:
                        e_v = set(e_u)
                        e_v.remove(u)
                        e_v.add(v)
                        e_uv = set(e_u)
                        e_uv.add(v)
                        if self.chg.check_edge(e_u) and self.chg.check_edge(e_v):
                            H.set_edge_metadata(e_u, bool(self.chg.get_edge_metadata(e_u) + self.chg.get_edge_metadata(e_v)))
                        elif (not self.chg.check_edge(e_u)) and self.chg.check_edge(e_v):
                            H.set_edge_metadata(e_u, self.chg.get_edge_metadata(e_v))
                        elif self.chg.check_edge(e_u) and (not self.chg.check_edge(e_v)):
                            H.set_edge_metadata(e_u, self.chg.get_edge_metadata(e_u))
                        elif (not self.chg.check_edge(e_u)) and (not self.chg.check_edge(e_v)):
                            assert self.chg.check_edge(e_uv)
                            H.set_edge_metadata(e_u, False)
                        assert H.get_edge_metadata(e_u) is True or H.get_edge_metadata(e_u) is False
                self.chg = H
            elif edge_weight < 0:
                self.chg.set_edge_metadata((u, v), True)
            else:
                print('edge_weight == 0.')
                break

        object_fun = sum(self.chg.get_weights())

        return object_fun

    def bec(self):

        num_nodes = self.chg.num_nodes()
        for t in range(num_nodes - 1):
            edges = self.chg.get_edges(size=2)
            if len(edges) == 0:
                break
            weights = self.chg.get_weights(size=2)
            sizes = [len(self.chg.get_node_metadata(edge[0])) + len(self.chg.get_node_metadata(edge[1])) for edge in edges]
            weights = [weights[i]/sizes[i] for i in range(len(weights))]
            max_weight = max(weights)
            if max_weight <= 0.:
                break
            max_weight_index = weights.index(max_weight)
            u, v = edges[max_weight_index][0], edges[max_weight_index][1]

            incident_edges = self.chg.get_incident_edges(v)
            new_edges = []
            for edge in incident_edges:
                if edge != (u, v) and edge != (v, u):
                    edge = set(edge)
                    edge.remove(v)
                    edge.add(u)
                    edge = tuple(sorted(edge))
                    if edge not in new_edges:
                        new_edges.append(edge)
            new_edges_add_weights = []
            for edge in new_edges:
                weight = 0.
                edge_2 = set(edge)
                edge_2.remove(u)
                edge_2.add(v)
                if self.chg.check_edge(edge_2):
                    weight += self.chg.get_weight(edge_2)
                edge_3 = set(edge)
                edge_3.add(v)
                if self.chg.check_edge(edge_3):
                    weight += self.chg.get_weight(edge_3)
                new_edges_add_weights.append(weight)

            v_data_contain = self.chg.get_node_metadata(v)
            self.chg.remove_node(v)
            u_data_contain = self.chg.get_node_metadata(u)
            self.chg.set_node_metadata(u, u_data_contain | v_data_contain)

            self.chg.add_edges(new_edges, weights=new_edges_add_weights)

        object_fun = sum(self.chg.get_weights())

        return object_fun


def run_best(HigherOrderMulticutEnv, dataset):

    obj_final_list = []
    for i in range(len(dataset)):
        env = HigherOrderMulticutEnv(dataset[i])
        obj_value = env.best()
        obj_final_list.append(obj_value)

    return obj_final_list


def run_first(HigherOrderMulticutEnv, dataset):

    obj_final_list = []
    for i in range(len(dataset)):
        env = HigherOrderMulticutEnv(dataset[i])
        obj_value = env.first()
        obj_final_list.append(obj_value)

    return obj_final_list


def run_vote(HigherOrderMulticutEnv, dataset):

    obj_final_list = []
    for i in range(len(dataset)):
        env = HigherOrderMulticutEnv(dataset[i])
        obj_value = env.vote()
        obj_final_list.append(obj_value)

    return obj_final_list


def run_pivot(HigherOrderMulticutEnv, dataset):

    obj_final_list = []
    for i in range(len(dataset)):
        env = HigherOrderMulticutEnv(dataset[i])
        obj_value = env.pivot()
        obj_final_list.append(obj_value)

    return obj_final_list


def run_gaec(HigherOrderMulticutEnv, dataset):

    obj_final_list = []
    for i in range(len(dataset)):
        env = HigherOrderMulticutEnv(dataset[i])
        obj_value = env.gaec()
        obj_final_list.append(obj_value)

    return obj_final_list


def run_gf(HigherOrderMulticutEnv, dataset):

    obj_final_list = []
    for i in range(len(dataset)):
        env = HigherOrderMulticutEnv(dataset[i])
        obj_value = env.gf()
        obj_final_list.append(obj_value)

    return obj_final_list


def run_bec(HigherOrderMulticutEnv, dataset):

    obj_final_list = []
    for i in range(len(dataset)):
        env = HigherOrderMulticutEnv(dataset[i])
        obj_value = env.bec()
        obj_final_list.append(obj_value)

    return obj_final_list


if __name__ == '__main__':

    # e_u = (6,2)
    # e_v = set(e_u)
    # print(1, e_v)
    # e_v.remove(2)
    # print(2, e_v)
    # e_v.add(7)
    # print(3, e_v)
    # e_uv = set(e_u)
    # print(4, e_uv)
    # e_uv.add(7)
    # print(5, e_uv)

    # '''
    # MODEL_NAME = 'SNEMI3D-4'
    # MODEL_NAME = 'CREMI-A-4'
    # MODEL_NAME = 'CREMI-B-4'
    # MODEL_NAME = 'CREMI-C-4'
    # MODEL_NAME = 'FIB25-4'
    MODEL_NAME = 'image-seg/image-seg'
    # MODEL_NAME = 'modularity-clustering/karate'
    # MODEL_NAME = 'knott-3d-150/knott-3d-150'
    # MODEL_NAME = 'BA-160'
    print(MODEL_NAME)

    hg_original = pickle.load(open('../%s/test_hgs_3.pkl' % MODEL_NAME, 'rb'))
    initial_costs = []
    for i in range(len(hg_original)):
        cost = hg_original[i].get_weights()
        initial_costs.append(sum(cost))

    csvfile = open('../%s/baseline_results_3.csv' % MODEL_NAME, 'w', newline='')
    writer = csv.writer(csvfile)

    writer.writerow(['Initial'] + [cost for cost in initial_costs])

    time_1 = time.time()
    obj_best = run_best(HigherOrderMulticutEnv, hg_original.copy())
    time_2 = time.time()
    obj_first = run_first(HigherOrderMulticutEnv, hg_original.copy())
    time_3 = time.time()
    obj_vote = run_vote(HigherOrderMulticutEnv, hg_original.copy())
    time_4 = time.time()
    obj_pivot = run_pivot(HigherOrderMulticutEnv, hg_original.copy())
    time_5 = time.time()
    obj_gaec = run_gaec(HigherOrderMulticutEnv, hg_original.copy())
    time_6 = time.time()
    obj_gf = run_gf(HigherOrderMulticutEnv, hg_original.copy())
    time_7 = time.time()
    obj_bec = run_bec(HigherOrderMulticutEnv, hg_original.copy())
    time_8 = time.time()

    writer.writerow(['H-BEST'] + obj_best + [''] + [''] + [str(time_2 - time_1)] + [sum(obj_best)])
    writer.writerow(['H-FIRST'] + obj_first + [''] + [''] + [str(time_3 - time_2)] + [sum(obj_first)])
    writer.writerow(['H-VOTE'] + obj_vote + [''] + [''] + [str(time_4 - time_3)] + [sum(obj_vote)])
    writer.writerow(['H-PIVOT'] + obj_pivot + [''] + [''] + [str(time_5 - time_4)] + [sum(obj_pivot)])
    writer.writerow(['H-GAEC'] + obj_gaec + [''] + [''] + [str(time_6 - time_5)] + [sum(obj_gaec)])
    writer.writerow(['H-GF'] + obj_gf + [''] + [''] + [str(time_7 - time_6)] + [sum(obj_gf)])
    writer.writerow(['H-BEC'] + obj_bec + [''] + [''] + [str(time_8 - time_7)] + [sum(obj_bec)])

    csvfile.close()
    # '''
