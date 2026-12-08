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
    plt.rcParams['figure.figsize'] = (7.75, 3.8)  # (12.5, 3.3)
    # mpl.rcParams['xtick.minor.size'] = 0
    # mpl.rcParams['xtick.minor.width'] = 0

    ax = plt.subplot(121)
    x_cplex = np.array([80, 100])
    x = np.array([80, 100, 120, 140, 160])
    cplex = np.array([943.71, 25337.80])
    best = np.array([5.81, 10.73, 17.22, 27.50, 38.02])
    first = np.array([6.96, 12.56, 20.83, 32.19, 44.98])
    vote = np.array([5.92, 11.08, 18.02, 27.35, 39.45])
    pivot = np.array([0.33, 0.47, 0.62, 0.82, 1.00])
    gaec = np.array([0.37, 0.51, 0.65, 0.83, 1.00])
    gf = np.array([5.70, 8.71, 12.41, 16.63, 21.66])
    bec = np.array([0.58, 0.84, 1.15, 1.47, 1.87])
    ours_3 = np.array([142.26, 260.20, 405.61, 633.49, 900.48])

    plt.plot(x_cplex, cplex, 'seagreen', ls='-', lw='2', label='CPLEX', marker='s')
    plt.plot(x, best, 'lightgreen', ls='-', lw='2', label='BEST', marker='s')
    plt.plot(x, first, 'lightsteelblue', ls='-', lw='2', label='FIRST', marker='s')
    plt.plot(x, vote, 'lightblue', ls='-', lw='2', label='VOTE', marker='s')
    plt.plot(x, pivot, 'slategrey', ls='-', lw='2', label='PIVOT', marker='s')
    plt.plot(x, gaec, 'm', ls='-', lw='2', label='GAEC', marker='s')
    plt.plot(x, gf, 'b', ls='-', lw='2', label='GF', marker='s')
    plt.plot(x, bec, 'dodgerblue', ls='-', lw='2', label='BEC', marker='s')
    plt.plot(x, ours_3, 'r', ls='-', lw='2', label='Ours (J=3)', marker='s')

    plt.xlim(72.5, 180)
    # plt.xscale('log')
    ax.set_xscale('log')
    # plt.xticks(np.array([20, 40, 60]))
    ax.set_xticks([80, 100, 120, 140, 160])
    # ax.get_xaxis().set_major_formatter(FormatStrFormatter('%d'))
    ax.get_xaxis().set_major_formatter(ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(NullFormatter())

    plt.ylim(0, 70000)
    plt.yscale('symlog')
    plt.xlabel('# Nodes', fontdict={'size': 14.5})
    plt.ylabel('Running Time (seconds)', fontdict={'size': 13})
    plt.title('BA', fontdict={'size': 14.5})
    # plt.legend(loc='upper right', title='111')

    # plt.legend(loc='upper right')
    plt.legend(loc='right', bbox_to_anchor=(1.55, 0.5), fontsize=9.5)

    plt.subplots_adjust(wspace=0.155, bottom=0.125)

    # plt.show()

    plt.savefig('runtime_large.pdf', dpi=500)
