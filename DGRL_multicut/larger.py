import torch
import pickle
import joblib
import csv
import time
import numpy as np
from message import Generate_dataset, load_graphs
from graph_embedding import HG
from rl_common import GraphEdgeEnv
from dqn import Agent
from cmd_args import cmd_args


IS_GPU = False
CUDA = 'cuda:0'
NUM_TEST_GRAPHS = 50
NUM_TEST_NODES = 160
IS_TO_GENERATE = True


if __name__ == '__main__':

    # inputs = [['BA-20', 'BA40-BL33', 'BA-60'], [3, 4, 3], 'BA-80']
    # inputs = [['BA-20', 'BA40-BL33', 'BA-60'], [3, 4, 3], 'BA-100']
    # inputs = [['BA-20', 'BA40-BL33', 'BA-60'], [3, 4, 3], 'BA-120']
    # inputs = [['BA-20', 'BA40-BL33', 'BA-60'], [3, 4, 3], 'BA-140']
    inputs = [['BA-20', 'BA40-BL33', 'BA-60'], [3, 4, 3], 'BA-160']
    # inputs = [['ER-20', 'ER-40', 'ER-60'], [3, 4, 3], 'ER-80']  # 0.05
    # inputs = [['ER-20', 'ER-40', 'ER-60'], [3, 4, 3], 'ER-100']  # 0.05
    # inputs = [['ER-20', 'ER-40', 'ER-60'], [3, 4, 3], 'ER-120']  # 0.05
    # inputs = [['WS-20', 'WS-40', 'WS-60'], [3, 4, 3], 'WS-80']
    # inputs = [['WS-20', 'WS-40', 'WS-60'], [3, 4, 3], 'WS-100']
    # inputs = [['WS-20', 'WS-40', 'WS-60'], [3, 4, 3], 'WS-120']

    # inputs = [['WS-20', 'WS-40', 'WS-60'], [3, 4, 3], 'WS-100/1']
    # inputs = [['WS-20', 'WS-40', 'WS-60'], [3, 4, 3], 'WS-100/2']
    # inputs = [['WS-20', 'WS-40', 'WS-60'], [3, 4, 3], 'WS-100/3']
    # inputs = [['WS-20', 'WS-40', 'WS-60'], [3, 4, 3], 'WS-100/a']
    # inputs = [['WS-20', 'WS-40', 'WS-60'], [3, 4, 3], 'WS-100/b']
    # inputs = [['WS-20', 'WS-40', 'WS-60'], [3, 4, 3], 'WS-100/c']

    PATH = inputs[0]
    NUM = inputs[1]
    ORIGINAL = inputs[2]
    print(PATH, NUM, ORIGINAL)

    csvfile = open('../%s/our_results.csv' % ORIGINAL, 'w', newline='')
    writer = csv.writer(csvfile)

    if IS_TO_GENERATE:
        output = Generate_dataset(NUM_TEST_GRAPHS, NUM_TEST_NODES)
        hg_list, hg_original = load_graphs(output)
        pickle.dump(hg_original, open('../%s/test_hgs.pkl' % ORIGINAL, 'wb'), protocol=4)
    else:
        hg_original = pickle.load(open('../%s/test_hgs.pkl' % ORIGINAL, 'rb'))
        hg_list = [HG(hg_original[j]) for j in range(len(hg_original))]

    for k in range(len(PATH)):

        argsm = np.load('../%s/args.npz.npy' % PATH[k], allow_pickle=True)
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
        # print(cmd_args)

        env = GraphEdgeEnv()
        agent = Agent(hg_list, hg_original, env)
        print("\nStarting Testing Loop\n")

        sorted_obj_sum = joblib.load(open('../%s/sorted_valid.pkl' % PATH[k], 'rb'))

        for i in range(int(NUM[k])):
            print(i)

            j = sorted_obj_sum[i][0]

            if IS_GPU:
                agent.net.load_state_dict(torch.load('../%s/savemodels/checkpoint-%05d.pth' % (PATH[k], j), map_location=lambda storage, loc: storage.cuda(CUDA)))
            else:
                agent.net.load_state_dict(torch.load('../%s/savemodels/checkpoint-%05d.pth' % (PATH[k], j), map_location=torch.device('cpu')))
            start = time.time()
            objectives = agent.test()
            end = time.time()

            writer.writerow(['#' + str(j)] + objectives + [''] + [''] + [str(end - start)] + [sum(objectives)])

    csvfile.close()
