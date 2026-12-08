import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
from matplotlib.ticker import ScalarFormatter, NullFormatter
import csv


if __name__ == '__main__':

    plt.rcParams['font.family'] = 'arial'
    plt.rcParams['figure.figsize'] = (10.5, 3.5)

    ax = plt.subplot(131)

    data_list = []
    with open('../BA-20/results_test.csv', 'r') as csv_data:
        reader = csv.reader(csv_data)
        for line in reader:
            data_list.append(line)
    # print(data_list)
    print(len(data_list), [len(i) for i in data_list])

    obj_array = np.array([[float(data[i+1]) for i in range(50)] for data in data_list])
    # print(obj_array)
    print(obj_array.shape)

    optimal = []
    for i in range(30):
        l = np.min(obj_array[:(i+1)], axis=0)
        optimal.append(np.sum(l))
    print(optimal)

    plt.plot([(i+1) for i in range(len(optimal))], optimal, 'r', ls='-', lw='2', label='Ours')
    plt.plot([1, 30], [-569.25] * 2, 'm', ls='--', lw='1.5', label='GAEC')
    plt.plot([1, 30], [-565.85] * 2, 'dodgerblue', ls='--', lw='1.5', label='BEC')
    plt.plot([1, 30], [-573.37] * 2, 'gold', ls='--', lw='1.5', label='CGC')
    plt.plot([1, 30], [-574.82] * 2, 'c', ls='--', lw='1.5', label='FM (GAEC)')
    plt.plot([1, 30], [-575.17] * 2, 'aqua', ls='--', lw='1.5', label='FM (KLj)')
    plt.plot([1, 30], [-575.59] * 2, 'peru', ls='--', lw='1.5', label='KLj')

    plt.xlim(0, 32)
    plt.ylim(-579.5, -564.5)
    plt.xlabel('H', fontdict={'size': 15})
    plt.ylabel('Total Objective Value', fontdict={'size': 13.5})
    plt.title('BA' + '\u2013' + '20', size=15)

    ax = plt.subplot(132)

    data_list = []
    with open('../BA40-BL22-SH/results_test.csv', 'r') as csv_data:
        reader = csv.reader(csv_data)
        for line in reader:
            data_list.append(line)
    # print(data_list)
    print(len(data_list), [len(i) for i in data_list])

    obj_array = np.array([[float(data[i + 1]) for i in range(50)] for data in data_list])
    # print(obj_array)
    print(obj_array.shape)

    optimal = []
    for i in range(30):
        l = np.min(obj_array[:(i + 1)], axis=0)
        optimal.append(np.sum(l))
    print(optimal)

    plt.plot([(i + 1) for i in range(len(optimal))], optimal, 'r', ls='-', lw='2', label='Ours')
    plt.plot([1, 30], [-1215.11] * 2, 'm', ls='--', lw='1.5', label='GAEC')
    plt.plot([1, 30], [-1212.12] * 2, 'dodgerblue', ls='--', lw='1.5', label='BEC')
    plt.plot([1, 30], [-1226.85] * 2, 'gold', ls='--', lw='1.5', label='CGC')
    plt.plot([1, 30], [-1224.41] * 2, 'c', ls='--', lw='1.5', label='FM (GAEC)')
    plt.plot([1, 30], [-1224.41] * 2, 'aqua', ls='--', lw='1.5', label='FM (KLj)')
    plt.plot([1, 30], [-1239.39] * 2, 'peru', ls='--', lw='1.5', label='KLj')

    plt.xlim(0, 32)
    plt.ylim(-1260, -1208)
    plt.xlabel('H', fontdict={'size': 15})
    # plt.ylabel('Total Objective Value', fontdict={'size': 12})
    plt.title('BA' + '\u2013' + '40', size=15)

    ax = plt.subplot(133, facecolor='white')

    data_list = []
    with open('../BA-60-20000/results_test.csv', 'r') as csv_data:
        reader = csv.reader(csv_data)
        for line in reader:
            data_list.append(line)
    # print(data_list)
    print(len(data_list), [len(i) for i in data_list])

    obj_array = np.array([[float(data[i + 1]) for i in range(50)] for data in data_list])
    # print(obj_array)
    print(obj_array.shape)

    optimal = []
    for i in range(30):
        l = np.min(obj_array[:(i + 1)], axis=0)
        optimal.append(np.sum(l))
    print(optimal)

    plt.plot([(i + 1) for i in range(len(optimal))], optimal, 'r', ls='-', lw='2', label='Ours')
    plt.plot([1, 30], [-1821.72] * 2, 'm', ls='--', lw='1.5', label='GAEC')
    plt.plot([1, 30], [-1828.83] * 2, 'dodgerblue', ls='--', lw='1.5', label='BEC')
    plt.plot([1, 30], [-1838.66] * 2, 'gold', ls='--', lw='1.5', label='CGC')
    plt.plot([1, 30], [-1836.23] * 2, 'c', ls='--', lw='1.5', label='FM (GAEC)')
    plt.plot([1, 30], [-1836.40] * 2, 'aqua', ls='--', lw='1.5', label='FM (KLj)')
    plt.plot([1, 30], [-1851.10] * 2, 'peru', ls='--', lw='1.5', label='KLj')

    plt.xlim(0, 32)
    plt.ylim(-1868.5, -1817.5)
    plt.xlabel('H', fontdict={'size': 15})
    # plt.ylabel('Total Objective Value', fontdict={'size': 12})
    plt.title('BA' + '\u2013' + '60', size=15)
    plt.legend(loc='upper right', framealpha=1, fontsize=10.5)

    plt.subplots_adjust(wspace=0.225, bottom=0.125)

    # plt.show()

    plt.savefig('sensitivity.pdf', dpi=500)
