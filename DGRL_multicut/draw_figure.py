import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
from matplotlib.ticker import ScalarFormatter, NullFormatter


if __name__ == '__main__':

    plt.rcParams['font.family'] = 'serif'
    # plt.rcParams['font.family'] = 'DejaVu Sans'
    # plt.rcParams.update({
    #     "text.usetex": True,
    #     "font.family": "serif",
    #     "font.serif": ["Computer Modern"],
    # })
    plt.rcParams['figure.figsize'] = (12.7, 3.8)  # (12.5, 3.3)
    # mpl.rcParams['xtick.minor.size'] = 0
    # mpl.rcParams['xtick.minor.width'] = 0

    ax = plt.subplot(141)
    x = np.array([20, 40, 60])
    cplex = np.array([2.03, 7.83, 65.04])
    best = np.array([0.19, 0.96, 2.75])
    first = np.array([0.22, 1.19, 3.27])
    vote = np.array([0.19, 0.96, 2.74])
    pivot = np.array([0.05, 0.12, 0.21])
    gaec = np.array([0.06, 0.15, 0.25])
    gf = np.array([0.41, 1.49, 3.20])
    bec = np.array([0.08, 0.20, 0.36])
    ours_1 = np.array([1.72, 9.06, 22.05])
    ours_10 = np.array([16.54, 85.04, 212.58])

    plt.plot(x, cplex, 'seagreen', ls='-', lw='2', label='CPLEX', marker='s')
    plt.plot(x, best, 'lightgreen', ls='-', lw='2', label='BEST', marker='s')
    plt.plot(x, first, 'lightsteelblue', ls='-', lw='2', label='FIRST', marker='s')
    plt.plot(x, vote, 'lightblue', ls='-', lw='2', label='VOTE', marker='s')
    plt.plot(x, pivot, 'slategrey', ls='-', lw='2', label='PIVOT', marker='s')
    plt.plot(x, gaec, 'm', ls='-', lw='2', label='GAEC', marker='s')
    plt.plot(x, gf, 'b', ls='-', lw='2', label='GF', marker='s')
    plt.plot(x, bec, 'dodgerblue', ls='-', lw='2', label='BEC', marker='s')
    plt.plot(x, ours_1, 'coral', ls='-', lw='2', label='Ours (J=1)', marker='s')
    plt.plot(x, ours_10, 'r', ls='-', lw='2', label='Ours (J=10)', marker='s')

    plt.xlim(15, 80)
    # plt.xscale('log')
    ax.set_xscale('log')
    # plt.xticks(np.array([20, 40, 60]))
    ax.set_xticks([20, 40, 60])
    # ax.get_xaxis().set_major_formatter(FormatStrFormatter('%d'))
    ax.get_xaxis().set_major_formatter(ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(NullFormatter())

    plt.ylim(0, 500)
    plt.yscale('symlog')
    plt.xlabel('# Nodes', fontdict={'size': 15})
    plt.ylabel('Running Time (seconds)', fontdict={'size': 13.5})
    plt.title('BA', fontdict={'size': 15})
    # plt.legend(loc='upper right', title='111')

    ax = plt.subplot(142)
    x = np.array([20, 40, 60])
    cplex = np.array([4.06, 233.26, 25584.20])
    best = np.array([0.21, 0.93, 2.63])
    first = np.array([0.22, 1.01, 2.78])
    vote = np.array([0.20, 0.92, 2.63])
    pivot = np.array([0.05, 0.12, 0.21])
    gaec = np.array([0.07, 0.16, 0.26])
    gf = np.array([0.44, 1.48, 3.13])
    bec = np.array([0.09, 0.21, 0.37])
    ours_1 = np.array([1.86, 8.69, 23.19])
    ours_10 = np.array([19.26, 86.21, 233.31])

    plt.plot(x, cplex, 'seagreen', ls='-', lw='2', label='CPLEX', marker='s')
    plt.plot(x, best, 'lightgreen', ls='-', lw='2', label='BEST', marker='s')
    plt.plot(x, first, 'lightsteelblue', ls='-', lw='2', label='FIRST', marker='s')
    plt.plot(x, vote, 'lightblue', ls='-', lw='2', label='VOTE', marker='s')
    plt.plot(x, pivot, 'slategrey', ls='-', lw='2', label='PIVOT', marker='s')
    plt.plot(x, gaec, 'm', ls='-', lw='2', label='GAEC', marker='s')
    plt.plot(x, gf, 'b', ls='-', lw='2', label='GF', marker='s')
    plt.plot(x, bec, 'dodgerblue', ls='-', lw='2', label='BEC', marker='s')
    plt.plot(x, ours_1, 'coral', ls='-', lw='2', label='Ours (J=1)', marker='s')
    plt.plot(x, ours_10, 'r', ls='-', lw='2', label='Ours (J=10)', marker='s')

    plt.xlim(15, 80)
    # plt.xscale('log')
    ax.set_xscale('log')
    # plt.xticks(np.array([20, 40, 60]))
    ax.set_xticks([20, 40, 60])
    # ax.get_xaxis().set_major_formatter(FormatStrFormatter('%d'))
    ax.get_xaxis().set_major_formatter(ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(NullFormatter())

    plt.ylim(0, 50000)
    plt.yscale('symlog')

    plt.xlabel('# Nodes', fontdict={'size': 15})
    # plt.ylabel('running time (seconds)')
    plt.title('WS', fontdict={'size': 15})
    # plt.legend(loc='upper right', title='111')

    ax = plt.subplot(143)
    x = np.array([20, 40, 60])
    cplex = np.array([1.32, 93.15, 36436.19])
    best = np.array([0.16, 0.98, 3.04])
    first = np.array([0.17, 1.07, 3.31])
    vote = np.array([0.15, 0.97, 2.96])
    pivot = np.array([0.04, 0.15, 0.25])
    gaec = np.array([0.05, 0.20, 0.38])
    gf = np.array([0.30, 1.52, 4.15])
    bec = np.array([0.06, 0.23, 0.54])
    ours_1 = np.array([1.38, 8.92, 29.81])
    ours_10 = np.array([13.44, 88.94, 301.46])

    plt.plot(x, cplex, 'seagreen', ls='-', lw='2', label='CPLEX', marker='s')
    plt.plot(x, best, 'lightgreen', ls='-', lw='2', label='BEST', marker='s')
    plt.plot(x, first, 'lightsteelblue', ls='-', lw='2', label='FIRST', marker='s')
    plt.plot(x, vote, 'lightblue', ls='-', lw='2', label='VOTE', marker='s')
    plt.plot(x, pivot, 'slategrey', ls='-', lw='2', label='PIVOT', marker='s')
    plt.plot(x, gaec, 'm', ls='-', lw='2', label='GAEC', marker='s')
    plt.plot(x, gf, 'b', ls='-', lw='2', label='GF', marker='s')
    plt.plot(x, bec, 'dodgerblue', ls='-', lw='2', label='BEC', marker='s')
    plt.plot(x, ours_1, 'coral', ls='-', lw='2', label='Ours (J=1)', marker='s')
    plt.plot(x, ours_10, 'r', ls='-', lw='2', label='Ours (J=10)', marker='s')

    plt.xlim(15, 80)
    # plt.xscale('log')
    ax.set_xscale('log')
    # plt.xticks(np.array([20, 40, 60]))
    ax.set_xticks([20,40,60])
    # ax.get_xaxis().set_major_formatter(FormatStrFormatter('%d'))
    ax.get_xaxis().set_major_formatter(ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(NullFormatter())

    plt.ylim(0, 70000)
    plt.yscale('symlog')
    # ax.set_yscale('log')
    plt.xlabel('# Nodes', fontdict={'size': 15})
    # plt.ylabel('running time (seconds)')
    plt.title('ER', fontdict={'size': 15})
    # plt.legend(loc='upper right')
    plt.legend(loc='right', bbox_to_anchor=(1.625, 0.5), fontsize=8.8)

    plt.subplots_adjust(wspace=0.155, bottom=0.125)

    plt.show()

    # plt.savefig('runtime.pdf', dpi=500)
