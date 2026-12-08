import pickle
import numpy as np
import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from message import Generate_dataset, load_graphs
from rl_common import GraphEdgeEnv
from graph_embedding import HG
from dqn import Agent
from cmd_args import cmd_args


PATH = cmd_args.folder_name
GLOBAL_NUM_GRAPHS = cmd_args.num_graphs
NUM_NODES = cmd_args.num_nodes
# ORIGINAL = 'BA-40'
ORIGINAL = PATH
print(PATH, ORIGINAL)


if __name__ == '__main__':

    # if not os.path.exists(PATH):
    #     os.makedirs(PATH)
    argsm = cmd_args._get_kwargs()
    np.savetxt("../%s/args.csv" % PATH, np.array(argsm), delimiter=',', fmt='%s')
    np.save("../%s/args.npz" % PATH, argsm)

    if cmd_args.is_to_generate:
        output = Generate_dataset(GLOBAL_NUM_GRAPHS, NUM_NODES)
        hg_list, hg_original = load_graphs(output)
        pickle.dump(hg_original, open('../%s/train_hgs.pkl' % ORIGINAL, 'wb'), protocol=4)
    else:
        hg_original = pickle.load(open('../%s/train_hgs.pkl' % ORIGINAL, 'rb'))
        hg_list = [HG(hg_original[j]) for j in range(len(hg_original))]

    env = GraphEdgeEnv()
    print("len g_list:", len(hg_list))

    agent = Agent(hg_list, hg_original, env)
    print("\nStarting Training Loop\n")
    agent.train()
