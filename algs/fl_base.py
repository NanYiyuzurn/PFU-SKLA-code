import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import copy
import numpy as np
import time
from utils import *
import pandas as pd

from alg_utils.ada_hessian import AdaHessian
from transformers import AdamW


class Base(object):
    def __init__(self, args):
        super(Base, self).__init__()
        self.args = args
        self.log_dir = f"logs/retrain_{self.args.forget_paradigm}_{self.args.data_name}_{self.args.alpha}"

    def FL_Trrain(self, init_global_model, client_all_loaders, test_loader, FL_params):

        print('\\n')
        print(5 * "#" + "  Federated Training Start  " + 5 * "#")
        all_global_models = list()
        all_client_models = list()
        global_model = init_global_model
        result_list = []

        all_global_models.append(global_model)

        checkpoints_ls = []
        avg_acc = 0
        for epoch in range(FL_params.global_epoch):
            last_avg_acc = avg_acc
            selected_clients = list(
                np.random.choice(range(FL_params.num_user), size=int(FL_params.num_user * FL_params.fraction),
                                 replace=False))
            select_client_loaders = list()
            for idx in selected_clients:
                select_client_loaders.append(client_all_loaders[idx])

            client_models = self.global_train_once(epoch, global_model, select_client_loaders, test_loader, FL_params,
                                                   checkpoints_ls)

            all_client_models += client_models
            global_model = self.fedavg(client_models)
            all_global_models.append(copy.deepcopy(global_model).to('cpu'))

            all_idx = [k for k in range(FL_params.num_user)]
            client_test_acc = []

            for client_idx in all_idx:
                (test_loss, test_acc) = self.test(global_model, test_loader[client_idx], FL_params)
                client_test_acc.append(test_acc)
                result_list.append([epoch, client_idx, test_loss, test_acc])
            global_model.to('cpu')
            avg_acc = sum(client_test_acc) / len(client_test_acc)

            print("FL Round = {}, Global Model Accuracy= {}".format(epoch, avg_acc))

        df = pd.DataFrame(result_list, columns=['Epoch', 'Client_id', 'Test_acc', 'Test_loss'])
        if self.args.save_normal_result:
            df.to_csv('./results/{}/Acc_loss_fl_data_{}_distri_{}.csv'.format(self.args.save_path, FL_params.data_name,
                                                                              FL_params.alpha))

        print(5 * "#" + "  Federated Training End  " + 5 * "#")

        return all_global_models, all_client_models

    def FL_Retrain(self, init_global_model, client_all_loaders, test_loaders, FL_params):
        if (FL_params.if_retrain == False):
            raise ValueError('FL_params.if_retrain should be set to True, if you want to retrain FL model')

        print('\\n')
        print(5 * "#" + "  Federated Retraining Start  " + 5 * "#")
        std_time = time.time()
        global_model = copy.deepcopy(init_global_model)
        checkpoints_ls = []
        result_list = []
        for epoch in range(FL_params.global_epoch):
            selected_clients = list(
                np.random.choice(range(FL_params.num_user), size=int(FL_params.num_user * FL_params.fraction),
                                 replace=False))
            if FL_params.forget_paradigm == 'client':  # 将需要遗忘的客户端排除在外
                selected_clients = [value for value in selected_clients if value not in FL_params.forget_client_idx]

            self.select_forget_idx = list()
            record = -1
            for idx in selected_clients:
                record += 1
                if idx in self.args.forget_client_idx:
                    self.select_forget_idx.append(record)
            select_client_loaders = select_part_sample(self.args, client_all_loaders, selected_clients)

            client_models = self.global_train_once(epoch, global_model, select_client_loaders, test_loaders, FL_params,
                                                   checkpoints_ls)
            global_model = self.fedavg(client_models)
            if self.args.forget_paradigm == 'client':
                avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(self, epoch, global_model, self.args,
                                                                          test_loaders)
                print('Epoch {}, Remember Test Acc={}, Forget Test Acc={}'.format(epoch, avg_r_acc, avg_f_acc))
            elif self.args.forget_paradigm == 'class':
                avg_f_acc, avg_r_acc, test_result_ls = test_class_forget(self, epoch, global_model, self.args,
                                                                         test_loaders)
                print('Epoch {}, Remember Test Acc={}, Forget Test Acc={}'.format(epoch, avg_r_acc, avg_f_acc))
            elif self.args.forget_paradigm == 'sample':
                avg_jingdu, avg_acc_zero, avg_test_acc, test_result_ls = test_backdoor_forget(self, epoch, global_model,
                                                                                              self.args, test_loaders)
                print('Epoch={}, jingdu={}, acc_zero={}, avg_test_acc={}'.format(epoch, avg_jingdu, avg_acc_zero,
                                                                                 avg_test_acc))
            result_list.extend(test_result_ls)

        end_time = time.time()
        consume_time = end_time - std_time
        if FL_params.forget_paradigm == 'client':
            df = pd.DataFrame(result_list,
                              columns=['Epoch', 'Client_id', 'Class_id', 'Label_num', 'Test_acc', 'Test_loss'])
        elif FL_params.forget_paradigm == 'class':
            df = pd.DataFrame(result_list, columns=['Epoch', 'Client_id', 'Class_id', 'Test_acc', 'Test_loss'])
        elif FL_params.forget_paradigm == 'sample':
            df = pd.DataFrame(result_list, columns=['Epoch', 'Client_id', 'Jingdu', 'Acc_zero', 'Test_acc'])
        df['Comsume_time'] = consume_time

        if self.args.cut_sample == 1.0:
            if self.args.save_normal_result:
                df.to_csv(
                    './results/{}/{}/Acc_loss_retrain_{}_data_{}_distri_{}_fnum_{}.csv'.format(self.args.save_path,
                                                                                               self.args.forget_paradigm,
                                                                                               self.args.forget_paradigm,
                                                                                               self.args.data_name,
                                                                                               self.args.alpha,
                                                                                               len(self.args.forget_class_idx)))
        elif self.args.cut_sample < 1.0:
            if self.args.save_normal_result:
                df.to_csv(
                    './results/{}/{}/Acc_loss_retrain_{}_data_{}_distri_{}_fnum_{}_partdata_{}.csv'.format(
                        self.args.save_path, self.args.forget_paradigm,
                        self.args.forget_paradigm,
                        self.args.data_name,
                        self.args.alpha,
                        len(self.args.forget_class_idx), self.args.cut_sample))

        print(5 * "#" + "  Federated Retraining End  " + 5 * "#")
        return global_model

    def global_train_once(self, epoch, global_model, client_data_loaders, test_loaders, FL_params, checkpoints_ls):
        global_model.to(FL_params.device)

        client_models = []
        lr = FL_params.lr

        for idx, client_data in enumerate(client_data_loaders):
            model = copy.deepcopy(global_model)
            if self.args.data_name == 'text':
                optimizer = AdamW(model.parameters(), lr=1e-5)
            else:
                optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
            model.train()

            paradigm_lower = str(self.args.paradigm).lower()
            if self.args.paradigm == 'infocom22' and self.args.if_unlearning == True:
                self.local_train_infocom22(model, optimizer, client_data_loaders[idx], FL_params)
            else:
                model = self.local_train(model, optimizer, client_data_loaders[idx], FL_params)

            client_models.append(model)

            if self.args.paradigm in ('fused', 'fused_classifier', 'pfu_skla'):
                for name, param in model.named_parameters():
                    for name_, param_ in global_model.named_parameters():
                        if name == name_:
                            pdist = nn.PairwiseDistance(p=1)
                            diff = pdist(param.data.view(-1), param_.data.view(-1))
                            diff = torch.norm(diff)
                            self.param_change_dict[name] = diff
                            self.param_size[name] = param.data.numel()
            model.to(FL_params.device)
        return client_models

    def global_train_once_opl(self, epoch, global_model, client_data_loaders, test_loaders, FL_params, checkpoints_ls):
        global_model.to(FL_params.device)

        client_models = []
        lr = FL_params.lr

        for idx, client_data in enumerate(client_data_loaders):
            model = copy.deepcopy(global_model)
            if self.args.data_name == 'text':
                optimizer = AdamW(model.parameters(), lr=1e-5)
            else:
                optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)

            model = self.local_train_opl(model, optimizer, client_data_loaders[idx], FL_params)

            client_models.append(model)

            model.to(FL_params.device)
        return client_models


    def span_model_params_to_vec(self, model):
        """将模型参数转换为向量（完全按照FedOSD的实现）"""
        param_vec = []
        model_params = model.state_dict()
        for layer in model_params.keys():
            flat = model_params[layer].clone().flatten()
            param_vec.append(torch.nn.Parameter(flat, requires_grad=False))  # 使用Parameter而不是Variable
        param_vec = torch.cat(param_vec)
        return param_vec

    def global_train_once_fedosd(self, epoch, global_model, client_data_loaders, test_loaders, FL_params,
                                 checkpoints_ls, initial_global_params):
        global_model.to(FL_params.device)
        client_models = []
        client_gradients = []  # 存储客户端梯度
        client_losses = []  # 存储客户端本地训练损失
        lr = FL_params.lr
        for idx, client_data in enumerate(client_data_loaders):
            model = copy.deepcopy(global_model)
            if self.args.data_name == 'text':
                optimizer = AdamW(model.parameters(), lr=1e-5)
            else:
                optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
            model.train()
            # 本地训练并获取损失

            avg_loss = self.local_train_FedOSD(model, optimizer, client_data_loaders[idx], FL_params)

            client_losses.append(avg_loss)
            # 按照FedOSD方式计算梯度: (初始参数 - 训练后参数) / lr
            trained_params = self.span_model_params_to_vec(model).to(FL_params.device)

            gradient = (initial_global_params - trained_params) / lr
            client_gradients.append(gradient)

            client_models.append(model)
            model.to(FL_params.device)

        return client_models, client_losses, client_gradients

    def calculate_gradient(self, initial_params, final_params):
        """计算参数梯度"""
        gradient = {}
        for key in initial_params.keys():
            gradient[key] = final_params[key] - initial_params[key]
        return gradient



    def local_train(self, model, optimizer, data_loader, FL_params):
        for local_epoch in range(FL_params.local_epoch):
            criteria = nn.CrossEntropyLoss()
            if self.args.data_name == 'text':
                for batch in data_loader:
                    optimizer.zero_grad()
                    input_ids = batch[0].to(FL_params.device)
                    input_ids = input_ids.long()
                    input_ids = input_ids.to(FL_params.device)
                    attention_mask = batch[1].to(FL_params.device)
                    labels = batch[2].to(FL_params.device)
                    outputs = model(input_ids, attention_mask)
                    logits = outputs.logits

                    if self.args.paradigm == 'fused_class_orthloss':
                        loss_ce = criteria(pred, target)
                        loss_ortho = self.orthogonal_loss(model)
                        loss = loss_ce + self.args.lambda_ortho * loss_ortho
                    else:
                        loss = criteria(pred, target)

                    loss.backward()
                    optimizer.step()
            else:
                for batch_idx, (data, target) in enumerate(data_loader):
                    if data.size(0) == 1:
                        continue  # 直接跳过当前批次，继续下一个批次

                    optimizer.zero_grad()
                    data = data.to(FL_params.device)
                    target = target.to(FL_params.device)
                    pred,features = model(data)

                    paradigm_lower = str(self.args.paradigm).lower()
                    if paradigm_lower in ['fused_class_orthloss','erpfu_nosca']:
                        loss_ce = criteria(pred, target)
                        loss_ortho = self.orthogonal_loss(model)
                        loss = loss_ce + self.args.lambda_ortho * loss_ortho
                    elif paradigm_lower in ['pfu_skla', 'pfu_skla_noclass']:
                        loss_ce = criteria(pred, target)
                        # loss_opl=self.get_oplloss(features,target,FL_params)
                        loss=loss_ce 
                        # loss=loss_ce + self.args.opl_lambda * loss_opl
                    else:
                        loss = criteria(pred, target)
                    loss.backward()
                    optimizer.step()
        return model

    def local_train_FedOSD(self, model, optimizer, train_loader, FL_params):
        """修改本地训练函数返回平均损失"""
        model.train()
        total_loss = 0.0
        num_batches = 0

        for epoch in range(FL_params.local_epoch):
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(FL_params.device), target.to(FL_params.device)
                optimizer.zero_grad()
                output,_ = model(data)
                loss = F.cross_entropy(output, target)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return model,avg_loss



    def get_oplloss(self,features,labels,FL_params):
        # 特征归一化
        features = F.normalize(features, p=2, dim=1)
        # 确保 labels 是合适的形状 (一维 -> 二维)
        if labels.dim() == 1:
            labels = labels.unsqueeze(1)  # 从 (50,) 变成 (50, 1)
        # 构建相似度矩阵
        mask = torch.eq(labels, labels.t()).bool()  # 现在 mask 是 (50, 50)
        # 获取 batch size
        batch_size = mask.size(0)
        # 创建单位矩阵 - 修复这里
        eye = torch.eye(batch_size, device=FL_params.device).bool()  # (50, 50)
        mask_pos = mask.masked_fill(eye, 0).float()
        mask_neg = (~mask).float()
        # features = features.view(features.size(0), -1)
        dot_prod = torch.matmul(features, features.t())
        pos_pairs_mean = (mask_pos * dot_prod).sum() / (mask_pos.sum() + 1e-6)
        neg_pairs_mean = (mask_neg * dot_prod).sum() / (mask_neg.sum() + 1e-6)
        gamma = 0.5
        loss = (1.0 - pos_pairs_mean) + gamma * neg_pairs_mean
        return loss
    def orthogonal_loss(self, model):
        loss_ortho = 0.0
        for name, param in model.named_parameters():
            # 仅在卷积核或线性层的权重上加正交约束
            if 'weight' in name and len(param.shape) >= 2:
                # 拉平卷积核为 (out_channels, -1)
                w = param.view(param.shape[0], -1)
                wt_w = torch.matmul(w, w.t())
                identity = torch.eye(wt_w.shape[0], device=w.device)
                loss_ortho += torch.norm(wt_w - identity, p='fro')
        return loss_ortho

    def local_train_infocom22(self, model, optimizer, data_loader, FL_params):
        optimizer = AdaHessian(model.parameters())
        for local_epoch in range(FL_params.local_epoch):
            for batch_idx, (data, target) in enumerate(data_loader):
                model.zero_grad()
                data = data.to(FL_params.device)
                target = target.to(FL_params.device)

                pred, _ = model(data)
                criteria = nn.CrossEntropyLoss()

                # loss = criteria(pred, target)
                if self.args.if_ortrain:
                    loss_ce = criteria(pred, target)
                    loss_ortho = self.orthogonal_loss(model)
                    loss = loss_ce + self.args.lambda_ortho * loss_ortho
                else:
                    loss = criteria(pred, target)

                loss.backward(create_graph=True)
                optimizer.step()
                optimizer.zero_grad()

    def test(self, model, test_loader, FL_params):
        for param in model.parameters():
            device = param.device
            break
        model.eval()
        test_loss = 0
        correct = 0
        total = 0
        true_zero_total = 0
        acc_true_zero_total = 0
        pred_zero_total = 0
        jingdu_pred_zero_total = 0
        criteria = nn.CrossEntropyLoss()
        with torch.no_grad():
            if self.args.data_name == 'text':
                for batch in test_loader:
                    model.to(FL_params.device)
                    input_ids = batch[0].to(FL_params.device)
                    input_ids = input_ids.long()
                    input_ids = input_ids.to(FL_params.device)
                    attention_mask = batch[1].to(FL_params.device)
                    target = batch[2].to(FL_params.device)
                    outputs = model(input_ids, attention_mask)
                    logits = outputs.logits
                    test_loss += criteria(logits, target)
                    pred = torch.argmax(logits, axis=1)
                    pred = pred.cpu()
                    target = target.cpu()
                    correct += torch.sum(torch.eq(pred, target)).item()
                    total += len(target)
            else:
                for data, target in test_loader:
                    data = data.to(device)
                    target = target.to(device)
                    model.to(device)
                    output,_ = model(data)
                    test_loss += criteria(output, target)  # sum up batch loss
                    pred = torch.argmax(output, axis=1)
                    pred = pred.cpu()
                    target = target.cpu()
                    if FL_params.forget_paradigm == 'sample':
                        pred_zero_indices = np.where(pred == 0)
                        pred_zero_count = np.count_nonzero(pred == 0)
                        pred_zero_total += pred_zero_count
                        for ele in target[pred_zero_indices]:
                            if ele == 0:
                                jingdu_pred_zero_total += 1
                        true_zero_indices = np.where(target == 0)
                        for ele1 in pred[true_zero_indices]:
                            if ele1 == 0:
                                acc_true_zero_total += 1
                        true_zero_count = np.count_nonzero(target == 0)
                        true_zero_total += true_zero_count
                        correct += torch.sum(torch.eq(pred, target)).item()
                        total += len(target)
                    else:
                        correct += torch.sum(torch.eq(pred, target)).item()
                        total += len(target)
        if FL_params.forget_paradigm == 'sample':
            if pred_zero_total == 0:
                jingdu = np.nan
            else:
                jingdu = jingdu_pred_zero_total / pred_zero_total
            if true_zero_total == 0:
                acc_zero = np.nan
            else:
                acc_zero = acc_true_zero_total / true_zero_total
            test_acc = correct / total
            return (jingdu, acc_zero, test_acc)
        else:
            test_loss /= len(test_loader.dataset)
            test_acc = correct / total
            return (test_loss, test_acc)

    def fedavg(self, local_models):
        global_model = copy.deepcopy(local_models[0])

        avg_state_dict = global_model.state_dict()
        local_state_dicts = list()
        for model in local_models:
            local_state_dicts.append(model.state_dict())

        for layer in avg_state_dict.keys():
            avg_state_dict[layer] = 0
            for client_idx in range(len(local_models)):
                avg_state_dict[layer] += local_state_dicts[client_idx][layer]
            if 'num_batches_tracked' in layer:
                avg_state_dict[layer] = (avg_state_dict[layer] / len(local_models)).long()
            else:
                avg_state_dict[layer] /= len(local_models)

        global_model.load_state_dict(avg_state_dict)
        return global_model

    def Fedavg_classifier_gradients(self, client_models, global_model):
        """
        只聚合分类器的梯度更新，返回更新后的全局模型
        保持与 aggregate_gradients 相同的逻辑，但只更新分类器层
        """
        global_model = copy.deepcopy(global_model)
        aggregated_weight = global_model.state_dict()

        # 统计分类器层
        classifier_layers = []
        for layer in aggregated_weight.keys():
            if any(key in layer for key in ['classifier', 'fc', 'head']):
                classifier_layers.append(layer)


        # 对每个分类器层进行聚合
        for layer in classifier_layers:
            # 收集所有客户端该层的梯度更新
            layer_gradients = []
            valid_clients = 0

            for i, client_model in enumerate(client_models):
                try:
                    client_state = client_model.state_dict()

                    # 计算客户端模型与全局模型的差异作为梯度更新
                    client_update = client_state[layer] - aggregated_weight[layer]
                    layer_gradients.append(client_update.float())
                    valid_clients += 1

                except Exception as e:
                    print(f"  Error processing client {i} for layer {layer}: {e}")
                    continue

            if valid_clients > 0:
                # 计算平均梯度更新
                layer_gradients = torch.stack(layer_gradients)
                global_lr=1
                global_delta =  global_lr* torch.mean(layer_gradients, dim=0)

                # 梯度投影（与 aggregate_gradients 相同的逻辑）
                if len(global_delta.shape) > 0:  # 确保不是标量
                    mean_global_delta = global_delta.mean(
                        dim=tuple(range(1, len(list(global_delta.size())))),
                        keepdim=True,
                    )
                    # Global Projection
                    aggregated_weight[layer] += global_lr * (global_delta - mean_global_delta)
                else:
                    # 对于标量，直接应用更新
                    aggregated_weight[layer] += global_delta
            else:
                print(f"  No valid clients for layer {layer}, keeping global parameters")

        # 加载更新后的参数到全局模型
        global_model.load_state_dict(aggregated_weight)
        return global_model

    def Fedavg_adapter_gradients(self, client_models, global_model):
        """
        FedAvg with global gradient centralization restricted to LoRA adapter layers.

        This mirrors `Fedavg_classifier_gradients`, but only aggregates parameters
        whose names contain 'lora_' (i.e., the sparse forgetting adapter weights).
        The base model parameters remain unchanged.
        """
        global_model = copy.deepcopy(global_model)
        aggregated_weight = global_model.state_dict()

        # 只选择 LoRA 适配器相关参数（名称中包含 'lora_'）
        adapter_layers = [layer for layer in aggregated_weight.keys() if 'lora_' in layer]

        for layer in adapter_layers:
            layer_gradients = []
            valid_clients = 0

            for i, client_model in enumerate(client_models):
                try:
                    client_state = client_model.state_dict()
                    client_update = client_state[layer] - aggregated_weight[layer]
                    layer_gradients.append(client_update.float())
                    valid_clients += 1
                except Exception as e:
                    print(f"  Error processing client {i} for adapter layer {layer}: {e}")
                    continue

            # 在计算 global_delta 后，添加类型转换
            if valid_clients > 0:
                layer_gradients = torch.stack(layer_gradients)
                global_lr = 1.0
                global_delta = global_lr * torch.mean(layer_gradients, dim=0)

                # Global gradient centralization（投影到零均值子空间）
                if len(global_delta.shape) > 0:
                    mean_global_delta = global_delta.mean(
                        dim=tuple(range(1, len(list(global_delta.size())))),
                        keepdim=True,
                    )
                    # 先计算修正后的 delta
                    adjusted_delta = global_lr * (global_delta - mean_global_delta)
                else:
                    adjusted_delta = global_delta

                # 关键修复：将 delta 转换为与目标参数相同的类型
                adjusted_delta = adjusted_delta.to(aggregated_weight[layer].dtype)
                # 执行更新
                aggregated_weight[layer] += adjusted_delta
            else:
                print(f"  No valid clients for adapter layer {layer}, keeping global parameters")

        # 加载更新后的参数到全局模型
        global_model.load_state_dict(aggregated_weight)
        return global_model

    def relearn_unlearning_knowledge(self, unlearning_model, client_all_loaders, test_loaders):
        # kept for compatibility with original project
        checkpoints_ls = []
        all_global_models = list()
        all_client_models = list()
        global_model = unlearning_model
        result_list = []

        all_global_models.append(global_model)
        std_time = time.time()
        for epoch in range(self.args.global_epoch):
            if self.args.forget_paradigm == 'client':
                select_client_loaders = list()
                for idx in self.args.forget_client_idx:
                    select_client_loaders.append(client_all_loaders[idx])
            elif self.args.forget_paradigm == 'class':
                select_client_loaders = list()
                client_loaders = select_forget_class(self.args, copy.deepcopy(client_all_loaders))
                for v in client_loaders:
                    if v is not None:
                        select_client_loaders.append(v)
            elif self.args.forget_paradigm == 'sample':
                select_client_loaders = list()
                client_loaders = select_forget_sample(self.args, copy.deepcopy(client_all_loaders))
                for v in client_loaders:
                    if v is not None:
                        select_client_loaders.append(v)
            client_models = self.global_train_once(epoch, global_model, select_client_loaders, test_loaders, self.args,
                                                   checkpoints_ls)

            all_client_models += client_models
            global_model = self.fedavg(client_models)
            all_global_models.append(copy.deepcopy(global_model).to('cpu'))
            end_time = time.time()

            consume_time = end_time - std_time

            if self.args.forget_paradigm == 'client':
                avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(self, epoch, global_model, self.args,
                                                                          test_loaders)
                for item in test_result_ls:
                    item.append(consume_time)
                result_list.extend(test_result_ls)
                df = pd.DataFrame(result_list,
                                  columns=['Epoch', 'Client_id', 'Class_id', 'Label_num', 'Test_acc', 'Test_loss',
                                           'Comsume_time'])
            elif self.args.forget_paradigm == 'class':
                avg_f_acc, avg_r_acc, test_result_ls = test_class_forget(self, epoch, global_model, self.args,
                                                                         test_loaders)
                for item in test_result_ls:
                    item.append(consume_time)
                result_list.extend(test_result_ls)
                df = pd.DataFrame(result_list,
                                  columns=['Epoch', 'Client_id', 'Class_id', 'Test_acc', 'Test_loss', 'Comsume_time'])
            elif self.args.forget_paradigm == 'sample':
                avg_jingdu, avg_acc_zero, avg_test_acc, test_result_ls = test_backdoor_forget(self, epoch, global_model,
                                                                                              self.args, test_loaders)
                for item in test_result_ls:
                    item.append(consume_time)
                result_list.extend(test_result_ls)
                df = pd.DataFrame(result_list,
                                  columns=['Epoch', 'Client_id', 'Jingdu', 'Acc_zero', 'Test_acc', 'Comsume_time'])

            global_model.to('cpu')

            print("Relearn Round = {}".format(epoch))

        if self.args.cut_sample == 1.0:
            df.to_csv('./results/{}/{}/relearn_data_{}_distri_{}_fnum_{}_algo_{}.csv'.format(self.args.save_path,
                                                                                             self.args.forget_paradigm,
                                                                                             self.args.data_name,
                                                                                             self.args.alpha,
                                                                                             len(self.args.forget_class_idx),
                                                                                             self.args.paradigm),
                      index=False)
        elif self.args.cut_sample < 1.0:
            df.to_csv(
                './results/{}/{}/relearn_data_{}_distri_{}_fnum_{}_algo_{}_partdata_{}.csv'.format(self.args.save_path,
                                                                                                   self.args.forget_paradigm,
                                                                                                   self.args.data_name,
                                                                                                   self.args.alpha,
                                                                                                   len(self.args.forget_class_idx),
                                                                                                   self.args.paradigm,
                                                                                                   self.args.cut_sample),
                index=False)
        return

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrthogonalProjectionLoss(nn.Module):
    def __init__(self, gamma=0.5):
        super(OrthogonalProjectionLoss, self).__init__()
        self.gamma = gamma

    def forward(self, features, labels=None):
        device = (torch.device('cuda') if features.is_cuda else torch.device('cpu'))

        #  features are normalized
        features = F.normalize(features, p=2, dim=1)

        labels = labels[:, None]  # extend dim

        mask = torch.eq(labels, labels.t()).bool().to(device)
        eye = torch.eye(mask.shape[0], mask.shape[1]).bool().to(device)

        mask_pos = mask.masked_fill(eye, 0).float()
        mask_neg = (~mask).float()
        dot_prod = torch.matmul(features, features.t())

        pos_pairs_mean = (mask_pos * dot_prod).sum() / (mask_pos.sum() + 1e-6)
        neg_pairs_mean = (mask_neg * dot_prod).sum() / (mask_neg.sum() + 1e-6)  # TODO: removed abs

        loss = (1.0 - pos_pairs_mean) + self.gamma * neg_pairs_mean

        return loss
