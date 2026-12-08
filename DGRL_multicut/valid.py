import torch
import pickle
import joblib
import csv
import os
import numpy as np
from message import Generate_dataset, load_graphs
from graph_embedding import HG
from rl_common import GraphEdgeEnv
from dqn import Agent
from cmd_args import cmd_args

# PATH = 'SNEMI3D-4'
# PATH = 'CREMI-A-4'
# PATH = 'CREMI-B-4'
# PATH = 'CREMI-C-4'
# PATH = 'FIB25-4'
# PATH = 'image-seg/image-seg'
# PATH = 'modularity-clustering/karate'
PATH = 'knott-3d-150/knott-3d-150'
# PATH = 'BA40-BL41'
# ORIGINAL = 'ER-20-0175'
ORIGINAL = PATH
NUM_VALID_GRAPHS = 50
NUM_VALID_NODES = 40
IS_TO_GENERATE = False
IS_GPU = False
CUDA = 'cuda:0'
print(PATH, ORIGINAL)


if __name__ == '__main__':

    '''
    argsm = np.load('../%s/args.npz.npy' % PATH, allow_pickle=True)
    for i in range(argsm.shape[0]):
        para_value = None
        if str(argsm[i][0]) in {'ctx', 'cuda', 'folder_name', 'graph_form', 'edge_weight', 'graph_embed_type'}:  # 6
            para_value = argsm[i][1]
        elif str(argsm[i][0]) in {'is_to_generate', 'isPretrain', 'isDone', 'isDueling', 'isDouble'} and str(argsm[i][1]) == 'True':  # 5
            para_value = True
        elif str(argsm[i][0]) in {'is_to_generate', 'isPretrain', 'isDone', 'isDueling', 'isDouble'} and str(argsm[i][1]) == 'False':
            para_value = False
        elif str(argsm[i][0]) in {'ER_edge_rate', 'target_replace_soft', 'memory_learn_start_rate', 'epsilon',
                                  'min_epsilon', 'epsilon_step_rate', 'gamma', 'learning_rate', 'lr_decay_rate',
                                  'min_learning_rate'}:  # 10
            para_value = float(argsm[i][1])
        elif str(argsm[i][0]) in {'num_graphs', 'num_nodes', 'num_sub_dataset', 'feat_dim', 'state_latent_dim',
                                  'action_latent_dim', 'cg_layers', 'sg_layers', 'big_cycles', 'memory_capacity',
                                  'batch_size', 'learn_freq', 'update_freq', 'N'}:  # 14
            if str(argsm[i][1]) == 'None':
                para_value = None
            else:
                para_value = int(argsm[i][1])
        setattr(cmd_args, str(argsm[i][0]), para_value)

    print(cmd_args)

    if IS_TO_GENERATE:
        output = Generate_dataset(NUM_VALID_GRAPHS, NUM_VALID_NODES)
        hg_list, hg_original = load_graphs(output)
        pickle.dump(hg_original, open('../%s/valid_hgs.pkl' % ORIGINAL, 'wb'), protocol=4)
    else:
        hg_original = pickle.load(open('../%s/valid_hgs.pkl' % ORIGINAL, 'rb'))
        hg_list = [HG(hg_original[j]) for j in range(len(hg_original))]

    env = GraphEdgeEnv()
    print("len hg_list:", len(hg_list))
    agent = Agent(hg_list, hg_original, env)
    print("\nStarting Validation Loop\n")

    # num_rows = 0
    # num_cols = 0
    # with open('../%s/results_valid_1.csv' % PATH, "r", encoding="utf-8") as f:
    #     reader = csv.reader(f)
    #     for row in reader:
    #         if any(cell.strip() != "" for cell in row):
    #             num_rows += 1
    #             num_cols = max(num_cols, len([c for c in row if c.strip() != ""]))
    # print(f"CSV dimensions: {num_rows} rows × {num_cols} columns")

    path_obj = '../%s/obj_sum_1.pkl' % PATH
    path_results = '../%s/results_valid_1.csv' % PATH
    print(path_obj, path_results)
    #
    # with open(path_results, 'r', encoding='utf-8') as f:
    #     rows = list(csv.reader(f))
    # if rows:
    #     rows = rows[:-1]
    # with open(path_results, 'w', newline='', encoding='utf-8') as f:
    #     writer = csv.writer(f)
    #     writer.writerows(rows)
    #
    # with open(path_results, 'r', encoding='utf-8') as f:
    #     rows = [row for row in csv.reader(f) if any(cell.strip() for cell in row)]
    # if len(rows) == 0:
    #     raise ValueError("CSV file is empty!")
    # start_int = int(rows[0][0].lstrip("#"))
    # end_int = int(rows[-1][0].lstrip("#"))
    # print(start_int, end_int)

    end_int = 0
    start_int = end_int + 1

    # csvfile = open(path_results, 'a', newline='')
    csvfile = open(path_results, 'w', newline='')
    writer = csv.writer(csvfile)

    # obj_sum = []

    for i in range(end_int, start_int + 5000 - 1):
    # for i in range(0, 5000):
    # for i in range(cmd_args.big_cycles):
    # for i in range(4):

        if i % 20 == 0:
            print(i)
        
        if IS_GPU:
            agent.net.load_state_dict(torch.load('../%s/savemodels/checkpoint-%05d.pth' % (PATH, i + 1), map_location=lambda storage, loc: storage.cuda(CUDA)))
        else:
            agent.net.load_state_dict(torch.load('../%s/savemodels/checkpoint-%05d.pth' % (PATH, i + 1), map_location=torch.device('cpu')))
        objectives = agent.test()

        writer.writerow(['#' + str(i + 1)] + objectives + [sum(objectives)])
        # obj_sum.append([i + 1, sum(objectives)])

    csvfile.flush()
    os.fsync(csvfile.fileno())
    csvfile.close()

    obj_sum = []
    with open(path_results, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        i = start_int
        for row in reader:
            obj_sum.append([i, float(row[-1])])
            i = i + 1
        assert i == start_int + 5000

    joblib.dump(obj_sum, path_obj)
    '''

    # '''
    obj_sum_1 = joblib.load(open('../%s/obj_sum_1.pkl' % PATH, 'rb'))
    obj_sum_2 = joblib.load(open('../%s/obj_sum_2.pkl' % PATH, 'rb'))
    obj_sum_3 = joblib.load(open('../%s/obj_sum_3.pkl' % PATH, 'rb'))
    obj_sum_4 = joblib.load(open('../%s/obj_sum_4.pkl' % PATH, 'rb'))
    obj_sum_5 = joblib.load(open('../%s/obj_sum_5.pkl' % PATH, 'rb'))
    obj_sum = obj_sum_1 + obj_sum_2 + obj_sum_3 + obj_sum_4 + obj_sum_5
    # obj_sum = obj_sum_1 + obj_sum_2 + obj_sum_3
    sorted_obj_sum = sorted(obj_sum, key=lambda x: x[1], reverse=False)
    joblib.dump(sorted_obj_sum, '../%s/sorted_valid.pkl' % PATH)
    print(sorted_obj_sum[:10])
    # '''
