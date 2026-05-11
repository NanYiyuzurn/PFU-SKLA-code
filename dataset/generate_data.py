import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset
from dataset.data_utils import data_set, separate_data, split_proxy
import numpy as np
import os
import pickle as pkl
import pandas as pd
import tqdm
import random
from transformers import BertTokenizer

MAX_VOCAB_SIZE = 10000
UNK, PAD = '<UNK>', '<PAD>'

# Allocate data to users


def data_init(FL_params):
    kwargs = {'num_workers': 0, 'pin_memory': True} if FL_params.device == 'cuda' else {}
    dataset_x = []
    dataset_at = []
    dataset_y = []

    trainset, testset = data_set(FL_params.data_name)

    test_loader = DataLoader(testset, batch_size=FL_params.test_batch_size, shuffle=True, num_workers=2, **kwargs)
    train_loader = DataLoader(trainset, batch_size=FL_params.local_batch_size, shuffle=True, num_workers=2, **kwargs)

    for train_data in train_loader:
        x_train, y_train = train_data
        dataset_x.extend(x_train.cpu().detach().numpy())
        dataset_y.extend(y_train.cpu().detach().numpy())
    if FL_params.forget_paradigm == 'client':
        for test_data in test_loader:
            x_test, y_test = test_data
            dataset_x.extend(x_test.cpu().detach().numpy())
            dataset_y.extend(y_test.cpu().detach().numpy())

    dataset_x = np.array(dataset_x)
    dataset_y = np.array(dataset_y)

    X, y, statistic = separate_data((dataset_x, dataset_y), FL_params.num_user, FL_params.num_classes, FL_params,
                                    FL_params.niid, FL_params.balance, FL_params.partition, class_per_client=2)

    client_loaders, test_loaders, proxy_client_loaders, proxy_test_loaders = split_proxy(X, y, FL_params)
    FL_params.datasize_ls = [len(k) for k in X]
    if FL_params.forget_paradigm == 'client':
        test_loaders = test_loaders
        proxy_test_loaders = proxy_test_loaders
    else:
        proxy_test_x = []
        proxy_test_y = []
        for i in range(FL_params.num_user):
            for x, y in test_loaders[i]:
                proxy_test_x.append(x)
                proxy_test_y.append(y)
        proxy_test_x = torch.cat(proxy_test_x).numpy()
        proxy_test_y = torch.cat(proxy_test_y).numpy()
        proxy_test_loader = DataLoader(TensorDataset(torch.tensor(proxy_test_x), torch.tensor(proxy_test_y)), batch_size=FL_params.test_batch_size, shuffle=True,drop_last=True)
        proxy_test_loaders = [proxy_test_loader for _ in range(FL_params.num_user)]
    return client_loaders, test_loaders, proxy_client_loaders, proxy_test_loaders


def cross_data_init(FL_params):
    # 确保使用CIFAR-10数据集（10个类别：0-9）
    assert FL_params.data_name == 'cifar10', "此设置仅适用于CIFAR-10数据集"
    kwargs = {'num_workers': 0, 'pin_memory': True} if FL_params.device == 'cuda' else {}
    dataset_x = []
    dataset_y = []

    # 加载CIFAR-10数据集（训练集+测试集，根据原文未明确区分，合并后划分）
    trainset, testset = data_set(FL_params.data_name)
    all_data = trainset + testset  # 合并所有数据用于划分（模拟原文"所有数据"的分配逻辑）

    # 提取所有样本和标签（转为numpy数组）
    for data in all_data:
        x, y = data
        dataset_x.append(x.numpy())  # 直接转为numpy（避免设备转移，简化逻辑）
        dataset_y.append(y)   # 标签转为标量
    dataset_x = np.array(dataset_x)
    dataset_y = np.array(dataset_y)

    # --------------------------核心：按原文设置划分数据--------------------------
    # 1. 确定遗忘客户端（假设为client 0，可通过参数指定）
    forget_client_idx = FL_params.forget_client_idx[0] if FL_params.forget_client_idx else 0
    other_clients = [i for i in range(FL_params.num_user) if i != forget_client_idx]
    assert len(other_clients) >= 1, "至少需要1个非遗忘客户端"

    # 2. 筛选所有类别为0的数据（用于划分重叠知识）
    class0_indices = np.where(dataset_y == 0)[0]
    # 划分：90%给遗忘客户端，10%给其他客户端（四舍五入确保整数）
    split_idx = int(0.9 * len(class0_indices))
    forget_class0 = class0_indices[:split_idx]    # 遗忘客户端的0类数据（90%）
    other_class0 = class0_indices[split_idx:]     # 其他客户端的0类数据（10%）

    # 3. 筛选所有类别为1的数据（仅分配给遗忘客户端，作为其专属知识）
    class1_indices = np.where(dataset_y == 1)[0]
    forget_class1 = class1_indices  # 全部1类数据给遗忘客户端

    # 4. 筛选类别2-9的数据（仅分配给其他客户端，作为其专属知识）
    class2_9_indices = []
    for c in range(2, 10):  # CIFAR-10的2-9类
        class2_9_indices.extend(np.where(dataset_y == c)[0])
    class2_9_indices = np.array(class2_9_indices)

    # 5. 合并遗忘客户端的所有数据索引（90% 0类 + 全部1类）
    forget_indices = np.concatenate([forget_class0, forget_class1])

    # 6. 合并其他客户端的所有数据索引（10% 0类 + 2-9类），并随机打乱
    other_all_indices = np.concatenate([other_class0, class2_9_indices])
    np.random.shuffle(other_all_indices)  # 随机分配给其他客户端

    # 7. 将其他客户端的数据平均分配给所有非遗忘客户端
    idx_ls = [[] for _ in range(FL_params.num_user)]
    idx_ls[forget_client_idx] = forget_indices  # 遗忘客户端的数据

    # 平均分割其他客户端数据（处理余数）
    total_other = len(other_all_indices)
    per_client = total_other // len(other_clients)
    remainder = total_other % len(other_clients)
    start = 0
    for i, client in enumerate(other_clients):
        end = start + per_client + (1 if i < remainder else 0)
        idx_ls[client] = other_all_indices[start:end]
        start = end

    # --------------------------生成客户端数据加载器--------------------------
    X = []
    y = []
    for user in range(FL_params.num_user):
        X.append(dataset_x[idx_ls[user]])
        y.append(dataset_y[idx_ls[user]])

    # 打印每个客户端的类别分布（验证是否符合设置）
    for i in range(FL_params.num_user):
        unique_labels = np.unique(y[i])
        print(f'client {i} 数据量: {len(X[i])}, 包含类别: {unique_labels}')
        if i == forget_client_idx:
            # 验证遗忘客户端是否包含0和1类，且不包含2-9类
            assert set(unique_labels) == {0, 1}, "遗忘客户端类别错误"
        else:
            # 验证其他客户端是否包含0和2-9类，且不包含1类
            assert 1 not in unique_labels, "其他客户端不应包含1类"
            assert 0 in unique_labels, "其他客户端应包含0类（重叠知识）"
            assert all(c in range(2, 10) for c in unique_labels if c != 0), "其他客户端应包含2-9类"

    # 生成数据加载器（保持原逻辑）
    client_loaders, test_loaders, proxy_client_loaders, proxy_test_loaders = split_proxy(X, y, FL_params)
    FL_params.datasize_ls = [len(k) for k in X]

    # 测试集设置：所有客户端共享测试集（按原文未特殊说明）
    test_loader = DataLoader(testset, batch_size=FL_params.test_batch_size, shuffle=True, **kwargs)
    test_loaders = [test_loader for _ in range(FL_params.num_user)]

    return client_loaders, test_loaders, proxy_client_loaders, proxy_test_loaders
# def cross_data_init(FL_params):
#     kwargs = {'num_workers': 0, 'pin_memory': True} if FL_params.device == 'cuda' else {}
#     dataset_x = []
#     dataset_y = []
#
#     trainset, testset = data_set(FL_params.data_name)
#
#     test_loader = DataLoader(testset, batch_size=FL_params.test_batch_size, shuffle=True, num_workers=2, **kwargs)
#     train_loader = DataLoader(trainset, batch_size=FL_params.local_batch_size, shuffle=True, num_workers=2,
#                               **kwargs)
#
#     for train_data in train_loader:
#         x_train, y_train = train_data
#         dataset_x.extend(x_train.cpu().detach().numpy())
#         dataset_y.extend(y_train.cpu().detach().numpy())
#     if FL_params.forget_paradigm == 'client':
#         for test_data in test_loader:
#             x_test, y_test = test_data
#             dataset_x.extend(x_test.cpu().detach().numpy())
#             dataset_y.extend(y_test.cpu().detach().numpy())
#
#     dataset_x = np.array(dataset_x)
#     dataset_y = np.array(dataset_y)
#
#     class_num = int(FL_params.num_classes/FL_params.num_user)
#     X = []
#     y = []
#     idx_ls = []
#     for user in range(FL_params.num_user):
#         idx = []
#         for i in range(class_num):
#             item = user*class_num + i
#             indices = [idx for idx, label in enumerate(dataset_y) if label == item]
#             idx.extend(indices)
#         idx_ls.append(idx)
#     corss_idx = idx_ls[0][:int(len(idx_ls[0])*0.01)]
#     idx_ls[0] = idx_ls[0][int(len(idx_ls[0])*0.01):]
#     idx_ls[1] = corss_idx + idx_ls[1]
#     remain_idx = []
#     for idx in range(1, FL_params.num_user):
#         remain_idx.extend(idx_ls[idx])
#     random.shuffle(remain_idx)
#     sublist_size = len(remain_idx) // (FL_params.num_user-len(FL_params.forget_client_idx))
#     remainder = len(remain_idx) % (FL_params.num_user-len(FL_params.forget_client_idx))
#
#     sublists = [remain_idx[i * sublist_size + min(i, remainder):(i + 1) * sublist_size + min(i + 1, remainder)] for i in
#                 range(9)]
#
#     for idx in range(1, FL_params.num_user):
#         idx_ls[idx] = sublists[idx-1]
#
#     for user in range(FL_params.num_user):
#         X.append(dataset_x[idx_ls[user]])
#         y.append(dataset_y[idx_ls[user]])
#
#     for i in range(FL_params.num_user):
#         print('client {} data size {} lable {}'.format(i, len(X[i]),np.unique(y[i])))
#
#     client_loaders, test_loaders, proxy_loader = split_proxy(X, y, FL_params)
#     FL_params.datasize_ls = [len(k) for k in X]
#     if FL_params.forget_paradigm == 'client':
#         test_loaders = test_loaders
#     else:
#         test_loaders = [test_loader for _ in range(FL_params.num_user)]
#
#     return client_loaders, test_loaders, proxy_loader
