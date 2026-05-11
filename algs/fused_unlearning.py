import time
import math
import pandas as pd
import torch
import torch.nn as nn

from models.Model_base import *
from models import LeNet_FashionMNIST, CNN_Cifar10, CNN_Cifar100
from utils import init_network, test_class_forget, test_client_forget
from dataset.data_utils import *
from algs.fl_base import Base
import torch.optim as optim
import copy
import logging
import matplotlib.pyplot as plt
from utils import *
import random
from models.Model_base import *

class PFUSKLA(Base):
    """
    PFU-SKLA 联邦训练 / 遗忘主流程。
    """

    def __init__(self, args):
        super(PFUSKLA, self).__init__(args)
        self.args = args
        self.log_dir = f"logs/pfu_skla_{self.args.data_name}_{self.args.alpha}"
        self.param_change_dict = {}
        self.param_size = {}
        self.device=args.device


    # -----------------------------
    # 标准联邦训练（无遗忘）
    # -----------------------------

    def train_normal_federaser(self, global_model, client_all_loaders, test_loaders):
        checkpoints_ls = []
        result_list = []
        param_list = []
        client_models_list=[]
        global_model_list=[]
        for name, _param in global_model.named_parameters():
            self.param_change_dict[name] = 0
            self.param_size[name] = 0

        for epoch in range(self.args.pretrain_global_epoch):
            selected_clients = list(
                np.random.choice(
                    range(self.args.num_user),
                    size=int(self.args.num_user * self.args.fraction),
                    replace=False,
                )
            )

            select_client_loaders = [client_all_loaders[idx] for idx in selected_clients]

            #  此处直接使用“原始模型”训练（非 LoRA）
            self.args.if_ortrain=True
            client_models = self.global_train_once(
                epoch, global_model, select_client_loaders, test_loaders, self.args, checkpoints_ls
            )


            global_model = self.fedavg(client_models)
            
            if (epoch + 1)%self.args.eraser_epoch==0:
                all_client_models = [model for idx, model in enumerate(client_models) if
                                          idx not in self.args.forget_client_idx]
                client_models_list.append(all_client_models)
                global_model_list.append(global_model)

            # 评测
            avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(
                    self, epoch, global_model, self.args, test_loaders
                )
            print("Epoch={}, avg_f_acc={}, avg_r_acc={}".format(epoch, avg_f_acc, avg_r_acc))
            result_list.extend(test_result_ls)


        # 保存结果
        df = pd.DataFrame(
                result_list, columns=["Epoch", "Client_id", "Class_id", "Label_num", "Test_acc", "Test_loss"]
            )
        if self.args.save_normal_result:
            df.to_csv(
                "./results/{}/Acc_loss_fl_{}_data_{}_distri_{}.csv".format(
                    self.args.save_path,self.args.forget_paradigm, self.args.data_name, self.args.alpha
                ),
                index=False,
            )

        return global_model_list, client_models_list
    def train_normal(self, global_model, client_all_loaders, test_loaders):
        checkpoints_ls = []
        result_list = []
        param_list = []
        client_models=None

        for name, _param in global_model.named_parameters():
            self.param_change_dict[name] = 0
            self.param_size[name] = 0

        for epoch in range(self.args.pretrain_global_epoch):
            selected_clients = list(
                np.random.choice(
                    range(self.args.num_user),
                    size=int(self.args.num_user * self.args.fraction),
                    replace=False,
                )
            )

            select_client_loaders = [client_all_loaders[idx] for idx in selected_clients]

            #  此处直接使用“原始模型”训练（非 LoRA）
            self.args.if_ortrain=True
            client_models = self.global_train_once(
                epoch, global_model, select_client_loaders, test_loaders, self.args, checkpoints_ls
            )

            global_model = self.fedavg(client_models)

            # 评测
            if self.args.forget_paradigm == "sample":
                avg_jingdu, avg_acc_zero, avg_test_acc, test_result_ls = test_backdoor_forget(
                    self, epoch, global_model, self.args, test_loaders
                )
                print(
                    "Epoch={}, jingdu={}, acc_zero={}, avg_test_acc={}".format(
                        epoch, avg_jingdu, avg_acc_zero, avg_test_acc
                    )
                )
                result_list.extend(test_result_ls)
            elif self.args.forget_paradigm == "client":
                avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(
                    self, epoch, global_model, self.args, test_loaders
                )
                print("Epoch={}, avg_f_acc={}, avg_r_acc={}".format(epoch, avg_f_acc, avg_r_acc))
                result_list.extend(test_result_ls)
            elif self.args.forget_paradigm == "class":
                avg_f_acc, avg_r_acc, test_result_ls = test_class_forget(
                    self, epoch, global_model, self.args, test_loaders
                )
                print("Epoch={}, avg_f_acc={}, avg_r_acc={}".format(epoch, avg_f_acc, avg_r_acc))
                result_list.extend(test_result_ls)

        #     if self.args.paradigm in ('fused', 'fused_class_orthloss'):
        #         diff_ls = list(self.param_change_dict.values())
        #         name = list(self.param_change_dict.keys())
        #         diff_ls_ = [float(i) for i in diff_ls]
        #         param_list.append(diff_ls_)
        #         diff_ls_.append(list(self.param_size.values()))
        # df = pd.DataFrame(param_list, columns=name)
        # df.to_csv('./results/{}/param_change_{}_distri_{}.csv'.format(self.args.save_path,self.args.data_name, self.args.paradigm))

        # # 可选：记录每轮参数变化（如果 Base.global_train_once 有填充）
        # if len(param_list) > 0:
        #     df_params = pd.DataFrame(param_list, columns=["param_change"])
        #     df_params.to_csv(
        #         "./results/{}/param_change_{}_distri_{}.csv".format(self.args.save_path,self.args.data_name, self.args.alpha),
        #         index=False,
        #     )

        torch.save(global_model.state_dict(), "save_model/{}/global_model_{}.pth".format(self.args.save_path,self.args.data_name))

        # 保存结果
        if self.args.forget_paradigm == "sample":
            df = pd.DataFrame(result_list, columns=["Epoch", "Client_id", "Jingdu", "Acc_zero", "Test_acc"])
        elif self.args.forget_paradigm == "client":
            df = pd.DataFrame(
                result_list, columns=["Epoch", "Client_id", "Class_id", "Label_num", "Test_acc", "Test_loss"]
            )
        elif self.args.forget_paradigm == "class":
            df = pd.DataFrame(result_list, columns=["Epoch", "Client_id", "Class_id", "Test_acc", "Test_loss"])
        else:
            df = pd.DataFrame(result_list)

        if self.args.save_normal_result:
            df.to_csv(
                "./results/{}/Acc_loss_fl_{}_data_{}_distri_{}.csv".format(
                    self.args.save_path,self.args.forget_paradigm, self.args.data_name, self.args.alpha
                ),
                index=False,
            )
        return global_model, client_models

    def _build_layer_param_mapping(self, model):
        """
        构建层名->参数名映射，自动适配 LeNet、ResNet、ViT-small：
        - 移除所有模型前缀（如 'model.'）
        - 保留各模型的原生层命名格式
          - LeNet：conv1、conv2、fc1 等
          - ResNet：layer1.0.conv1、layer4.1.conv2 等
          - ViT-small：blocks.0.attn.qkv、blocks.3.mlp.fc1 等
        """
        layer_mapping = {}
        encoder_layers = set()
        classifier_layers = set()
        model_type_str = str(type(model)).lower()

        for name, module in model.named_modules():
            # 1. 移除前缀（如 'model.'，支持嵌套前缀如 'model.base.'）
            clean_name = name.replace("model.", "").replace("base.", "")  # 可根据实际前缀扩展

            # 2. 编码器 / 分类器 分组标记
            is_encoder = False
            is_classifier = False

            # 卷积层（LeNet/ResNet 编码器部分）
            if "conv" in clean_name and (
                    any(prefix in clean_name for prefix in ["", "layer", "features"])  # 兼容LeNet的conv1、ResNet的layerX
            ):
                is_encoder = True

            # ViT 编码器中的注意力层 & MLP 中的 fc 层
            if "vit" in model_type_str and ("attn" in clean_name or "mlp.fc" in clean_name):
                is_encoder = True

            # 线性层：区分编码器内部 MLP 与 分类头
            if isinstance(module, nn.Linear):
                # ViT 编码器 MLP：blocks.xx.mlp.fc*
                if "mlp.fc" in clean_name:
                    is_encoder = True
                # 分类器：fc / fc1.. / classifier / linear_head / head 等
                elif (
                    "classifier" in clean_name
                    or clean_name.startswith("fc")
                    or clean_name.endswith(".fc")
                    or clean_name in ["fc", "linear_head", "head"]
                ):
                    is_classifier = True

            # 若既不是编码器也不是分类器层，则跳过（如 BN / pool 等）
            if not (is_encoder or is_classifier):
                continue

            # 3. 收集该层的参数名（weight/bias），同步去除前缀
            param_names = []
            if hasattr(module, "weight"):
                param_names.append(f"{clean_name}.weight")
            if hasattr(module, "bias") and module.bias is not None:
                param_names.append(f"{clean_name}.bias")

            if param_names:  # 只添加有参数的层
                layer_mapping[clean_name] = param_names
                if is_classifier:
                    classifier_layers.add(clean_name)
                else:
                    encoder_layers.add(clean_name)

        # 记录编码器 / 分类器层列表，供 PFU-SKLA 关键层选择使用
        self.pfu_skla_encoder_layers = sorted(list(encoder_layers))
        self.pfu_skla_classifier_layers = sorted(list(classifier_layers))

        return layer_mapping

    def _compute_opl_grad_norms_per_layer(self, model, data_loader, layer_to_params):
        """
        在给定客户端模型上，基于正交约束损失 L_ortho 反向传播一次，
        统计每一层的梯度范数 ||∇_{W_l} L_ortho||。
        该函数不会更新模型参数，只做一次性度量。

        说明：原实现使用的是特征 OPL 损失，这里按需求改为使用
        Base.orthogonal_loss(model) 中定义的模型参数正交损失。
        """
        device = self.args.device
        model.to(device)
        model.train()

        # 正交损失与输入数据无关，这里忽略 data_loader，仅对当前参数做一次性度量
        model.zero_grad()
        ortho_loss = self.orthogonal_loss(model)

        # 若模型中不存在需要正交化的权重，则返回零梯度
        if not isinstance(ortho_loss, torch.Tensor) or ortho_loss.item() == 0.0:
            return {layer: 0.0 for layer in layer_to_params.keys()}

        ortho_loss.backward()

        param_dict = dict(model.named_parameters())
        grad_norms = {}
        for layer_name, param_names in layer_to_params.items():
            sq_sum = 0.0
            for pname in param_names:
                param = param_dict.get(pname, None)
                if param is not None and param.grad is not None:
                    sq_sum += float(param.grad.detach().pow(2).sum().item())
            grad_norms[layer_name] = math.sqrt(sq_sum) if sq_sum > 0.0 else 0.0

        model.zero_grad()
        return grad_norms

    def train_normal_pfu_skla(self, global_model, client_all_loaders, test_loaders):
        """
        PFU-SKLA 预训练阶段：
        - 使用 CE + λ * OPL 进行本地训练（沿用现有 local_train 逻辑）
        - 每 K 轮根据参数差异 + OPL 梯度范数动态识别关键层 L_f
        - 返回最终全局模型与关键层列表 L_f
        """
        checkpoints_ls = []
        result_list = []
        client_models = None

        # 超参数：若 args 中未显式给出，则使用论文中的默认值
        update_freq = getattr(self.args, "pfu_skla_update_freq", 10)
        smooth_beta = getattr(self.args, "pfu_skla_smooth_beta", 0.8)
        num_key_layers = getattr(self.args, "pfu_skla_num_key_layers", 4)
        encoder_topk = getattr(self.args, "pfu_skla_encoder_topk", None)
        classifier_topk = getattr(self.args, "pfu_skla_classifier_topk", None)

        # 构建“层名 -> 参数名列表”的映射，并初始化滑动平均敏感度
        layer_to_params = self._build_layer_param_mapping(global_model)
        smooth_scores = {layer_name: 0.0 for layer_name in layer_to_params.keys()}
        key_layers = []  # L_f

        # 记录以便遗忘阶段直接复用
        self.pfu_skla_layer_to_params = layer_to_params

        for epoch in range(self.args.pretrain_global_epoch):
            selected_clients = list(
                np.random.choice(
                    range(self.args.num_user),
                    size=int(self.args.num_user * self.args.fraction),
                    replace=False,
                )
            )

            select_client_loaders = [client_all_loaders[idx] for idx in selected_clients]

            # 本轮开始前的全局模型参数（用于计算 Diff_l）
            global_state_before = {
                k: v.detach().clone() for k, v in global_model.state_dict().items()
            }

            # PFU-SKLA 预训练仍使用标准的 local_train（其中已包含 CE + λ·OPL）
            prev_if_unlearning = self.args.if_unlearning
            self.args.if_unlearning = False
            client_models = self.global_train_once(
                epoch, global_model, select_client_loaders, test_loaders, self.args, checkpoints_ls
            )

            # ---------- 动态关键层识别（每 update_freq 轮执行一次） ----------
            if update_freq > 0 and (epoch + 1) % update_freq == 0:
                M = len(client_models)
                # 初始化本轮的 Diff_l 与 GradNorm_l
                diff_current = {layer: 0.0 for layer in layer_to_params.keys()}
                gradnorm_current = {layer: 0.0 for layer in layer_to_params.keys()}

                for client_model, client_loader in zip(client_models, select_client_loaders):
                    client_state = client_model.state_dict()

                    # (a) 参数曼哈顿距离 Diff_l
                    for layer_name, param_names in layer_to_params.items():
                        layer_diff = 0.0
                        for pname in param_names:
                            if pname not in client_state:
                                continue
                            layer_diff += float(
                                torch.abs(client_state[pname] - global_state_before[pname]).sum().item()
                            )
                        diff_current[layer_name] += layer_diff

                    # (b) OPL 梯度范数 GradNorm_l   要换成正交损失
                    grad_norms = self._compute_opl_grad_norms_per_layer(
                        client_model, client_loader, layer_to_params
                    )
                    for layer_name, g_norm in grad_norms.items():
                        gradnorm_current[layer_name] += g_norm

                if M > 0:
                    for layer_name in layer_to_params.keys():
                        diff_current[layer_name] /= M
                        gradnorm_current[layer_name] /= M

                # 归一化并计算综合敏感度 S_l：对编码器/分类器分别归一化
                encoder_layers = getattr(self, "pfu_skla_encoder_layers", [])
                classifier_layers = getattr(self, "pfu_skla_classifier_layers", [])

                def _safe_max(values):
                    return max(values) if len(values) > 0 and max(values) > 0 else 1e-12

                # 编码器层的归一化因子
                encoder_diff_max = _safe_max([diff_current[l] for l in encoder_layers]) if encoder_layers else _safe_max(list(diff_current.values()))
                encoder_grad_max = _safe_max([gradnorm_current[l] for l in encoder_layers]) if encoder_layers else _safe_max(list(gradnorm_current.values()))
                # 分类器层的归一化因子
                classifier_diff_max = _safe_max([diff_current[l] for l in classifier_layers]) if classifier_layers else _safe_max(list(diff_current.values()))
                classifier_grad_max = _safe_max([gradnorm_current[l] for l in classifier_layers]) if classifier_layers else _safe_max(list(gradnorm_current.values()))

                current_score = {}
                for layer_name in layer_to_params.keys():
                    if layer_name in classifier_layers:
                        diff_max = classifier_diff_max
                        grad_max = classifier_grad_max
                    else:
                        diff_max = encoder_diff_max
                        grad_max = encoder_grad_max
                    norm_diff = diff_current[layer_name] / diff_max
                    norm_grad = gradnorm_current[layer_name] / grad_max
                    current_score[layer_name] = 0.5 * norm_diff + 0.5 * norm_grad

                # 更新滑动平均敏感度 SmoothDiff_l
                for layer_name in layer_to_params.keys():
                    smooth_scores[layer_name] = (
                        smooth_beta * smooth_scores[layer_name]
                        + (1.0 - smooth_beta) * current_score[layer_name]
                    )

                # 选取关键层 L_f：编码器 / 分类器 分别 Top-K
                # 若未显式设置 encoder_topk / classifier_topk，则回退为单一 Top-K 逻辑
                if encoder_topk is None and classifier_topk is None:
                    sorted_layers = sorted(
                        smooth_scores.items(), key=lambda kv: kv[1], reverse=True
                    )
                    key_layers = [name for name, _ in sorted_layers[:num_key_layers]]
                else:
                    e_k = max(0, encoder_topk if encoder_topk is not None else num_key_layers)
                    c_k = max(0, classifier_topk if classifier_topk is not None else 0)

                    # 编码器 Top-e_k
                    encoder_scores = [
                        (name, smooth_scores[name])
                        for name in encoder_layers
                        if name in smooth_scores
                    ]
                    encoder_scores.sort(key=lambda kv: kv[1], reverse=True)
                    top_encoder = [name for name, _ in encoder_scores[:e_k]]

                    # 分类器 Top-c_k
                    classifier_scores = [
                        (name, smooth_scores[name])
                        for name in classifier_layers
                        if name in smooth_scores
                    ]
                    classifier_scores.sort(key=lambda kv: kv[1], reverse=True)
                    top_classifier = [name for name, _ in classifier_scores[:c_k]]

                    key_layers = top_encoder + top_classifier

                    # 如两侧不足以凑满 num_key_layers，可从全局最高分中补足
                    if len(key_layers) < num_key_layers:
                        sorted_layers = sorted(
                            smooth_scores.items(), key=lambda kv: kv[1], reverse=True
                        )
                        for name, _ in sorted_layers:
                            if name not in key_layers:
                                key_layers.append(name)
                            if len(key_layers) >= num_key_layers:
                                break

                print(f"[PFU-SKLA] Epoch {epoch}: updated key layers L_f = {key_layers}")

            # ---------- 聚合全局模型 ----------
            global_model = self.fedavg(client_models)

            # 评测（沿用原 train_normal 逻辑）
            if self.args.forget_paradigm == "sample":
                avg_jingdu, avg_acc_zero, avg_test_acc, test_result_ls = test_backdoor_forget(
                    self, epoch, global_model, self.args, test_loaders
                )
                print(
                    "Epoch={}, jingdu={}, acc_zero={}, avg_test_acc={}".format(
                        epoch, avg_jingdu, avg_acc_zero, avg_test_acc
                    )
                )
                result_list.extend(test_result_ls)
            elif self.args.forget_paradigm == "client":
                avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(
                    self, epoch, global_model, self.args, test_loaders
                )
                print("Epoch={}, avg_f_acc={}, avg_r_acc={}".format(epoch, avg_f_acc, avg_r_acc))
                result_list.extend(test_result_ls)
            elif self.args.forget_paradigm == "class":
                avg_f_acc, avg_r_acc, test_result_ls = test_class_forget(
                    self, epoch, global_model, self.args, test_loaders
                )
                print("Epoch={}, avg_f_acc={}, avg_r_acc={}".format(epoch, avg_f_acc, avg_r_acc))
                result_list.extend(test_result_ls)

        # 保存最终全局模型
        torch.save(
            global_model.state_dict(),
            "save_model/{}/global_model_{}.pth".format(self.args.save_path, self.args.data_name),
        )

        # 保存预训练结果
        if self.args.forget_paradigm == "sample":
            df = pd.DataFrame(result_list, columns=["Epoch", "Client_id", "Jingdu", "Acc_zero", "Test_acc"])
        elif self.args.forget_paradigm == "client":
            df = pd.DataFrame(
                result_list, columns=["Epoch", "Client_id", "Class_id", "Label_num", "Test_acc", "Test_loss"]
            )
        elif self.args.forget_paradigm == "class":
            df = pd.DataFrame(result_list, columns=["Epoch", "Client_id", "Class_id", "Test_acc", "Test_loss"])
        else:
            df = pd.DataFrame(result_list)

        if self.args.save_normal_result:
            df.to_csv(
                "./results/{}/Acc_loss_fl_{}_data_{}_distri_{}.csv".format(
                    self.args.save_path, self.args.forget_paradigm, self.args.data_name, self.args.alpha
                ),
                index=False,
            )

        # 记录关键层列表，供遗忘阶段直接复用
        self.pfu_skla_key_layers = key_layers
        return global_model, client_models, key_layers

    # -----------------------------
    # 客户端级遗忘
    # -----------------------------
    def eraser_unlearning(self, old_client_models, new_client_models,
                          global_model_before_forget, global_model_after_forget):
        """
        FedEraser核心遗忘操作
        Formula: newGM_t+1 = newGM_t + ||oldCM - oldGM_t|| * (newCM - newGM_t) / ||newCM - newGM_t||
        """
        old_param_update = dict()  # oldCM - oldGM_t
        new_param_update = dict()  # newCM - newGM_t
        new_global_model_state = global_model_after_forget  # newGM_t
        return_model_state = dict()  # 最终返回的模型状态

        assert len(old_client_models) == len(new_client_models)

        # 获取目标设备（沿用全局模型设备，确保设备一致）
        device = next(iter(global_model_before_forget.values())).device

        for layer in global_model_before_forget.keys():
            # 关键修改1：初始化时显式转为浮点型（如float()），避免Long类型
            # 方式1：用global_model的参数类型（通常是float），乘以1.0确保浮点型
            old_param_update[layer] = (1.0 * global_model_before_forget[layer]).to(device)
            new_param_update[layer] = (1.0 * global_model_before_forget[layer]).to(device)
            return_model_state[layer] = (1.0 * global_model_before_forget[layer]).to(device)

            # 关键修改2：初始化值设为0.0（浮点型），而非0（整型）
            old_param_update[layer].zero_()  # 等价于 0.0 * 张量，确保浮点型
            new_param_update[layer].zero_()
            return_model_state[layer].zero_()

            # 计算平均客户端模型
            for ii in range(len(new_client_models)):
                # 客户端模型参数迁移到目标设备（保持与全局模型类型一致）
                new_client_state = {k: v.to(device, dtype=old_param_update[layer].dtype)
                                    for k, v in new_client_models[ii].state_dict().items()}
                old_client_state = {k: v.to(device, dtype=old_param_update[layer].dtype)
                                    for k, v in old_client_models[ii].state_dict().items()}

                # 累加时确保类型一致（浮点型）
                old_param_update[layer] += old_client_state[layer]
                new_param_update[layer] += new_client_state[layer]

            # 此时除法不会报错：浮点型 ÷ 整数 = 浮点型
            old_param_update[layer] /= len(new_client_models)  # oldCM（平均旧客户端模型）
            new_param_update[layer] /= len(new_client_models)  # newCM（平均新客户端模型）

            # 计算参数更新（全局模型参数也显式转为浮点型）
            old_param_update[layer] -= global_model_before_forget[layer].to(device, dtype=old_param_update[layer].dtype)
            new_param_update[layer] -= global_model_after_forget[layer].to(device, dtype=old_param_update[layer].dtype)

            # FedEraser核心公式（保持浮点型计算）
            step_length = torch.norm(old_param_update[layer])
            new_param_norm = torch.norm(new_param_update[layer]) + 1e-10  # 避免除零
            step_direction = new_param_update[layer] / new_param_norm

            return_model_state[layer] = new_global_model_state[layer].to(device, dtype=old_param_update[
                layer].dtype) + step_length * step_direction

        return return_model_state
    def forget_client_train_federaser(self, global_model_list, all_client_models_list,client_all_loaders, test_loaders):
        # 载入预训练全局模型

        # 初始评测
        avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(self, 1, global_model_list[-1], self.args, test_loaders)
        print("PFU-SKLA-epoch-{}-client forget, Avg_r_acc: {}, Avg_f_acc: {}".format("init", avg_r_acc, avg_f_acc))

        # 构建 LoRA 包装 —— 由 Lora 内部根据 args.paradigm 决定（支持 fused / fused_classifier）
        fused_model = global_model_list[-1]

        checkpoints_ls = []
        result_list = []
        consume_time = 0.0

        for epoch in range(self.args.global_epoch):
            fused_model.train()

            # 非遗忘客户端参与
            selected_clients = [i for i in range(self.args.num_user) if i not in self.args.forget_client_idx]
            select_client_loaders = select_part_sample(self.args, client_all_loaders, selected_clients)

            std_time = time.time()

            client_models = self.global_train_once(
                epoch, fused_model, select_client_loaders, test_loaders, self.args, checkpoints_ls
            )
            end_time = time.time()
            avg_model = self.fedavg(client_models)
            consume_time += end_time - std_time

            if (epoch + 1) % self.args.eraser_epoch == 0:
                ee = ((epoch + 1) / self.args.eraser_epoch) - 1
                unlearn_state_dict = self.eraser_unlearning(
                    all_client_models_list[int(ee)],  # 旧的本地模型
                    client_models,  # 新的本地模型
                    global_model_list[int(ee)].state_dict(),  # 旧的全局模型
                    avg_model.state_dict()  # 新的全局模型
                )
                fused_model.load_state_dict(unlearn_state_dict)
                global_model_list[int(ee)].load_state_dict(unlearn_state_dict)
                all_client_models_list[int(ee)]=client_models
            else:
                fused_model.load_state_dict(avg_model.state_dict())
            fused_model.eval()

            avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(self, epoch, fused_model, self.args, test_loaders)
            result_list.extend(test_result_ls)

            print("PFU-SKLA-epoch-{}-client forget, Avg_r_acc: {}, Avg_f_acc: {}".format(epoch, avg_r_acc, avg_f_acc))

        df = pd.DataFrame(
            result_list, columns=["Epoch", "Client_id", "Class_id", "Label_num", "Test_acc", "Test_loss"]
        )
        df["Comsume_time"] = consume_time

        if self.args.cut_sample == 1.0:
            if self.args.save_normal_result:
                df.to_csv(
                    "./results/{}/{}/Acc_loss_{}_{}_data_{}_distri_{}_fnum_{}.csv".format(
                        self.args.save_path,
                        self.args.forget_paradigm,
                        self.args.paradigm,
                        self.args.forget_paradigm,
                        self.args.data_name,
                        self.args.alpha,
                        len(self.args.forget_class_idx),
                    ),
                    index=False,
                )
        elif self.args.cut_sample < 1.0:
            if self.args.save_normal_result:
                df.to_csv(
                    "./results/{}/{}/Acc_loss_{}_{}_data_{}_distri_{}_fnum_{}_partdata_{}.csv".format(
                        self.args.save_path,
                        self.args.forget_paradigm,
                        self.args.paradigm,
                        self.args.forget_paradigm,
                        self.args.data_name,
                        self.args.alpha,
                        len(self.args.forget_class_idx),
                        self.args.cut_sample,
                    ),
                    index=False,
                )

        return global_model_list,all_client_models_list



    def forget_client_train(self, global_model,key_layers, client_all_loaders, test_loaders):
        # 载入预训练全局模型 global_model_cifar10_ERPFU.pth
        global_model.load_state_dict(torch.load("save_model/{}/global_model_{}.pth".format(self.args.save_path,self.args.data_name)))
        # global_model.load_state_dict(
        #     torch.load("save_model/cifar10_num20/global_model_cifar10_ERPFU.pth"))

        # 初始评测
        global_model.save_params()
        avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(self, 1, global_model, self.args, test_loaders)
        print("PFU-SKLA-epoch-{}-client forget, Avg_r_acc: {}, Avg_f_acc: {}".format("init", avg_r_acc, avg_f_acc))

        # 构建 LoRA 包装 —— 由 Lora 内部根据 args.paradigm 决定（支持 fused / fused_classifier）


        fused_model = Lora(self.args, copy.deepcopy(global_model),key_layers)
        torch.save(fused_model.state_dict(), "save_model/{}/global_{}_model_{}.pth".format(self.args.save_path,self.args.paradigm,self.args.data_name))

        checkpoints_ls = []
        result_list = []
        consume_time = 0.0

        for epoch in range(self.args.global_epoch):
            fused_model.train()
            # g_model=copy.deepcopy(fused_model)

            # 非遗忘客户端参与
            selected_clients = [i for i in range(self.args.num_user) if i not in self.args.forget_client_idx]
            select_client_loaders = select_part_sample(self.args, client_all_loaders, selected_clients)

            std_time = time.time()
            client_models = self.global_train_once(
                epoch, fused_model, select_client_loaders, test_loaders, self.args, checkpoints_ls
            )
            end_time = time.time()

            if self.args.paradigm == 'pfu_skla' and self.args.if_unlearning:
                avg_model = self.Fedavg_classifier_gradients(client_models,fused_model)
            else:
                avg_model = self.fedavg(client_models)
            consume_time += end_time - std_time

            diff = global_model.compute_diff()
            for name in self.param_change_dict:
                self.param_change_dict[name] = diff.get(name, 0.0)

            fused_model.load_state_dict(avg_model.state_dict())
            fused_model.eval()

            avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(self, epoch, fused_model, self.args, test_loaders)
            result_list.extend(test_result_ls)

            print("PFU-SKLA-epoch-{}-client forget, Avg_r_acc: {}, Avg_f_acc: {}".format(epoch, avg_r_acc, avg_f_acc))

        df = pd.DataFrame(
            result_list, columns=["Epoch", "Client_id", "Class_id", "Label_num", "Test_acc", "Test_loss"]
        )
        df["Comsume_time"] = consume_time

        if self.args.cut_sample == 1.0:
            if self.args.save_normal_result:
                df.to_csv(
                    "./results/{}/{}/Acc_loss_{}_{}_data_{}_distri_{}_fnum_{}.csv".format(
                        self.args.save_path,
                        self.args.forget_paradigm,
                        self.args.paradigm,
                        self.args.forget_paradigm,
                        self.args.data_name,
                        self.args.alpha,
                        len(self.args.forget_class_idx),
                    ),
                    index=False,
                )
        elif self.args.cut_sample < 1.0:
            if self.args.save_normal_result:
                df.to_csv(
                    "./results/{}/{}/Acc_loss_{}_{}_data_{}_distri_{}_fnum_{}_partdata_{}.csv".format(
                        self.args.save_path,
                        self.args.forget_paradigm,
                        self.args.paradigm,
                        self.args.forget_paradigm,
                        self.args.data_name,
                        self.args.alpha,
                        len(self.args.forget_class_idx),
                        self.args.cut_sample,
                    ),
                    index=False,
                )

        return fused_model

    def forget_client_train_FedOSD(self, global_model, client_all_loaders, test_loaders):
        # 载入预训练全局模型
        global_model.load_state_dict(torch.load("save_model/{}/global_model_{}.pth".format(self.args.save_path,self.args.data_name)))

        # 初始评测
        avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(self, 1, global_model, self.args, test_loaders)
        print("PFU-SKLA-epoch-{}-client forget, Avg_r_acc: {}, Avg_f_acc: {}".format("init", avg_r_acc, avg_f_acc))

        # 构建 LoRA 包装 —— 由 Lora 内部根据 args.paradigm 决定（支持 fused / fused_classifier）
        fused_model = copy.deepcopy(global_model)
        checkpoints_ls = []
        result_list = []
        consume_time = 0.0

        # FedOSD 初始化
        if self.args.paradigm == 'fedosd':
            fedosd_processor = FedOSDProcessor(self.args, global_model)
            initial_global_params = self.span_model_params_to_vec(global_model).to(self.device)


        for epoch in range(self.args.global_epoch):
            fused_model.train()
            # 非遗忘客户端参与
            selected_clients = [i for i in range(self.args.num_user) if i not in self.args.forget_client_idx]
            select_client_loaders = select_part_sample(self.args, client_all_loaders, selected_clients)
            std_time = time.time()
            self.args.if_ortrain = False

            if self.args.paradigm == 'fedosd':
                # FedOSD 训练流程
                client_models, client_losses,client_gradients = self.global_train_once_fedosd(
                    epoch, fused_model, select_client_loaders,
                    test_loaders, self.args, checkpoints_ls,initial_global_params)
                end_time = time.time()
                # FedOSD 梯度处理
                avg_model = fedosd_processor.process_gradients(client_models, client_losses,client_gradients, selected_clients,initial_global_params)
            else:
                # 原有训练流程
                client_models = self.global_train_once(
                    epoch, fused_model, select_client_loaders, test_loaders, self.args, checkpoints_ls
                )
                end_time = time.time()
                avg_model = self.fedavg(client_models)

            consume_time += end_time - std_time

            fused_model.load_state_dict(avg_model.state_dict())
            fused_model.eval()

            avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(self, epoch, fused_model, self.args, test_loaders)
            result_list.extend(test_result_ls)

            print("PFU-SKLA-epoch-{}-client forget, Avg_r_acc: {}, Avg_f_acc: {}".format(epoch, avg_r_acc, avg_f_acc))

        df = pd.DataFrame(
            result_list, columns=["Epoch", "Client_id", "Class_id", "Label_num", "Test_acc", "Test_loss"]
        )
        df["Comsume_time"] = consume_time

        if self.args.cut_sample == 1.0:
            if self.args.save_normal_result:
                df.to_csv(
                    "./results/{}/{}/Acc_loss_{}_{}_data_{}_distri_{}_fnum_{}.csv".format(
                        self.args.save_path,
                        self.args.forget_paradigm,
                        self.args.paradigm,
                        self.args.forget_paradigm,
                        self.args.data_name,
                        self.args.alpha,
                        len(self.args.forget_class_idx),
                    ),
                    index=False,
                )
        elif self.args.cut_sample < 1.0:
            if self.args.save_normal_result:
                df.to_csv(
                    "./results/{}/{}/Acc_loss_{}_{}_data_{}_distri_{}_fnum_{}_partdata_{}.csv".format(
                        self.args.save_path,
                        self.args.forget_paradigm,
                        self.args.paradigm,
                        self.args.forget_paradigm,
                        self.args.data_name,
                        self.args.alpha,
                        len(self.args.forget_class_idx),
                        self.args.cut_sample,
                    ),
                    index=False,
                )

        return fused_model


    # -----------------------------
    # 类别级遗忘
    # -----------------------------
    def forget_class(self, global_model,key_layers, client_all_loaders, test_loaders):
        checkpoints_ls = []
        result_list = []
        consume_time = 0.0

        # 构建带 LoRA 的模型（内部按 paradigm 决定是否只挂在分类器）
        fused_model = Lora(self.args, copy.deepcopy(global_model),key_layers)

        for epoch in range(self.args.global_epoch):
            fused_model.train()
            selected_clients = list(
                np.random.choice(
                    range(self.args.num_user),
                    size=int(self.args.num_user * self.args.fraction),
                    replace=False,
                )
            )
            select_client_loaders = select_part_sample(self.args, client_all_loaders, selected_clients)

            std_time = time.time()
            client_models = self.global_train_once(
                epoch, fused_model, select_client_loaders, test_loaders, self.args, checkpoints_ls
            )
            end_time = time.time()
            fused_model = self.fedavg(client_models)
            consume_time += end_time - std_time

            avg_f_acc, avg_r_acc, test_result_ls = test_class_forget(self, epoch, fused_model, self.args, test_loaders)
            result_list.extend(test_result_ls)
            print("Epoch={}, Remember Test Acc={}, Forget Test Acc={}".format(epoch, avg_r_acc, avg_f_acc))

        df = pd.DataFrame(result_list, columns=["Epoch", "Client_id", "Class_id", "Test_acc", "Test_loss"])
        df["Comsume_time"] = consume_time

        if self.args.cut_sample == 1.0:
            if self.args.save_normal_result:
                df.to_csv(
                    "./results/{}/{}/Acc_loss_fused_{}_data_{}_distri_{}_fnum_{}.csv".format(
                        self.args.save_path,
                        self.args.forget_paradigm,
                        self.args.forget_paradigm,
                        self.args.data_name,
                        self.args.alpha,
                        len(self.args.forget_class_idx),
                    ),
                    index=False,
                )
        elif self.args.cut_sample < 1.0:
            if self.args.save_normal_result:
                df.to_csv(
                    "./results/{}/{}/Acc_loss_fused_{}_data_{}_distri_{}_fnum_{}_partdata_{}.csv".format(
                        self.args.save_path,
                        self.args.forget_paradigm,
                        self.args.forget_paradigm,
                        self.args.data_name,
                        self.args.alpha,
                        len(self.args.forget_class_idx),
                        self.args.cut_sample,
                    ),
                    index=False,
                )

        return fused_model

    # -----------------------------
    # 样本级（后门）遗忘
    # -----------------------------
    def forget_sample(self, global_model,key_layers, client_all_loaders, test_loaders):
        checkpoints_ls = []
        result_list = []
        consume_time = 0.0

        global_model.load_state_dict(
            torch.load("save_model/{}/global_model_{}.pth".format(self.args.save_path, self.args.data_name)))

        # 构建带 LoRA 的模型（内部按 paradigm 决定是否只挂在分类器）
        fused_model = Lora(self.args, copy.deepcopy(global_model),key_layers)

        for epoch in range(self.args.global_epoch):
            fused_model.train()
            selected_clients = list(
                np.random.choice(
                    range(self.args.num_user),
                    size=int(self.args.num_user * self.args.fraction),
                    replace=False,
                )
            )

            self.select_forget_idx = []
            select_client_loaders = []
            record = -1
            for idx in selected_clients:
                select_client_loaders.append(client_all_loaders[idx])
                record += 1
                if idx in self.args.forget_client_idx:
                    self.select_forget_idx.append(record)

            std_time = time.time()
            client_models = self.global_train_once(
                epoch, fused_model, select_client_loaders, test_loaders, self.args, checkpoints_ls
            )
            end_time = time.time()
            fused_model = self.fedavg(client_models)
            consume_time += end_time - std_time

            avg_jingdu, avg_acc_zero, avg_test_acc, test_result_ls = test_backdoor_forget(
                self, epoch, fused_model, self.args, test_loaders
            )
            result_list.extend(test_result_ls)
            print(
                "Epoch={}, jingdu={}, acc_zero={}, avg_test_acc={}".format(
                    epoch, avg_jingdu, avg_acc_zero, avg_test_acc
                )
            )

        df = pd.DataFrame(result_list, columns=["Epoch", "Client_id", "Jingdu", "Acc_zero", "Test_acc"])
        df["Comsume_time"] = consume_time

        if self.args.cut_sample == 1.0:
            if self.args.save_normal_result:
                df.to_csv(
                    "./results/{}/{}/Acc_loss_{}_{}_data_{}_distri_{}_fnum_{}.csv".format(
                        self.args.save_path,
                        self.args.forget_paradigm,
                        self.args.paradigm,
                        self.args.forget_paradigm,
                        self.args.data_name,
                        self.args.alpha,
                        len(self.args.forget_class_idx),
                    ),
                    index=False,
                )
        elif self.args.cut_sample < 1.0:
            if self.args.save_normal_result:
                df.to_csv(
                    "./results/{}/{}/Acc_loss_{}_{}_data_{}_distri_{}_fnum_{}_partdata_{}.csv".format(
                        self.args.save_path,
                        self.args.forget_paradigm,
                        self.args.paradigm,
                        self.args.forget_paradigm,
                        self.args.data_name,
                        self.args.alpha,
                        len(self.args.forget_class_idx),
                        self.args.cut_sample,
                    ),
                    index=False,
                )

        return fused_model

    # -----------------------------
    # 重学（只在遗忘相关数据上重学）
    # -----------------------------
    def relearn_unlearning_knowledge(self, unlearning_model, client_all_loaders, test_loaders):
        checkpoints_ls = []
        all_global_models = []
        global_model = unlearning_model
        result_list = []

        all_global_models.append(global_model)
        std_time = time.time()

        for epoch in range(self.args.global_epoch):
            if self.args.forget_paradigm == "client":
                select_client_loaders = [client_all_loaders[idx] for idx in self.args.forget_client_idx]
            elif self.args.forget_paradigm == "class":
                select_client_loaders = []
                client_loaders = select_forget_class(self.args, copy.deepcopy(client_all_loaders))
                for v in client_loaders:
                    if v is not None:
                        select_client_loaders.append(v)
            elif self.args.forget_paradigm == "sample":
                select_client_loaders = []
                client_loaders = select_forget_sample(self.args, copy.deepcopy(client_all_loaders))
                for v in client_loaders:
                    if v is not None:
                        select_client_loaders.append(v)
            else:
                select_client_loaders = []

            client_models = self.global_train_once(
                epoch, global_model, select_client_loaders, test_loaders, self.args, checkpoints_ls
            )

            # 只在当前轮内使用 client_models 做聚合，避免长时间持有 GPU 上的模型列表导致显存泄漏
            global_model = self.fedavg(client_models)
            all_global_models.append(copy.deepcopy(global_model).to("cpu"))

            end_time = time.time()
            consume_time = end_time - std_time

            if self.args.forget_paradigm == "client":
                avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(
                    self, epoch, global_model, self.args, test_loaders
                )
                for item in test_result_ls:
                    item.append(consume_time)
                result_list.extend(test_result_ls)
                df = pd.DataFrame(
                    result_list,
                    columns=["Epoch", "Client_id", "Class_id", "Label_num", "Test_acc", "Test_loss", "Comsume_time"],
                )
            elif self.args.forget_paradigm == "class":
                avg_f_acc, avg_r_acc, test_result_ls = test_class_forget(
                    self, epoch, global_model, self.args, test_loaders
                )
                for item in test_result_ls:
                    item.append(consume_time)
                result_list.extend(test_result_ls)
                df = pd.DataFrame(
                    result_list, columns=["Epoch", "Client_id", "Class_id", "Test_acc", "Test_loss", "Comsume_time"]
                )
            elif self.args.forget_paradigm == "sample":
                avg_jingdu, avg_acc_zero, avg_test_acc, test_result_ls = test_backdoor_forget(
                    self, epoch, global_model, self.args, test_loaders
                )
                for item in test_result_ls:
                    item.append(consume_time)
                result_list.extend(test_result_ls)
                df = pd.DataFrame(
                    result_list, columns=["Epoch", "Client_id", "Jingdu", "Acc_zero", "Test_acc", "Comsume_time"]
                )
            else:
                df = pd.DataFrame(result_list)

            # 将当前全局模型移回 CPU，释放本轮占用的显存
            global_model.to("cpu")
            print("Relearn Round = {}".format(epoch))

        # 保存重学记录
        if self.args.cut_sample == 1.0:
            df.to_csv(
                "./results/{}/{}/relearn_data_{}_distri_{}_fnum_{}_algo_{}.csv".format(
                    self.args.save_path,
                    self.args.forget_paradigm,
                    self.args.data_name,
                    self.args.alpha,
                    len(self.args.forget_class_idx),
                    self.args.paradigm,  # 这里可为 fused 或 fused_classifier
                ),
                index=False,
            )
        elif self.args.cut_sample < 1.0:
            df.to_csv(
                "./results/{}/{}/relearn_data_{}_distri_{}_fnum_{}_algo_{}_partdata_{}.csv".format(
                    self.args.save_path,
                    self.args.forget_paradigm,
                    self.args.data_name,
                    self.args.alpha,
                    len(self.args.forget_class_idx),
                    self.args.paradigm,
                    self.args.cut_sample,
                ),
                index=False,
            )

        return


class FedOSDProcessor:
    def __init__(self, args, global_model):
        self.args = args
        self.global_model = global_model

    def cal_psedoinverse(self, matrix):
        """计算伪逆矩阵 - 完全按照FedOSD的实现"""
        U, s, V = torch.svd(matrix)
        primary_sigma_indices = torch.where(s >= 1e-6)[0]
        s[primary_sigma_indices] = 1 / s[primary_sigma_indices]
        S = torch.diag(s)
        psedoinverse = V @ S @ U.T
        return psedoinverse

    def get_nearest_orthogonal_direction(self, gr_locals, gu):
        """计算最近正交方向 - 完全按照FedOSD的实现"""
        start_time = time.time()
        A = gr_locals
        A_T = A.T
        c = gu

        AAT_1 = self.cal_psedoinverse(A @ A_T)
        Ac = A @ c.reshape(-1, 1)
        AAT_1_Ac = AAT_1 @ Ac
        d = c - (A_T @ AAT_1_Ac).reshape(-1)
        cal_time = time.time() - start_time
        return d, cal_time

    def process_gradients(self, client_models, client_losses, client_gradients, selected_clients,
                          initial_global_params):
        """修改process_gradients以接收损失值"""
        if len(client_gradients) == 0:
            return self.fedavg_osd(client_models)

        # 将损失转换为tensor（模拟FedOSD的处理）
        # l_locals = torch.Tensor(client_losses).float().to(self.device)

        # 将梯度堆叠成张量
        grad_tensors = torch.stack(client_gradients)  # shape: [num_clients, param_dim]

        # 分离遗忘客户端和非遗忘客户端的梯度
        gu_locals = []  # 遗忘客户端梯度
        gr_locals = []  # 非遗忘客户端梯度

        for idx, client_id in enumerate(selected_clients):
            if client_id in self.args.forget_client_idx:
                gu_locals.append(grad_tensors[idx])
            else:
                gr_locals.append(grad_tensors[idx])

        # 处理不同情况
        if len(gu_locals) > 0 and len(gr_locals) > 0:
            gu_locals = torch.stack(gu_locals)  # shape: [num_forget_clients, param_dim]
            gr_locals = torch.stack(gr_locals)  # shape: [num_retain_clients, param_dim]

            # 计算平均遗忘梯度
            weights = torch.ones(len(gu_locals)) / len(gu_locals)
            weights = weights.to(self.device)
            gu = weights @ gu_locals  # shape: [param_dim]
            gu_norm = torch.norm(gu)

            # 计算正交方向
            d, cal_time = self.get_nearest_orthogonal_direction(gr_locals, gu)

            # 归一化并保持原始梯度范数
            d = d / torch.norm(d) * gu_norm

            # 应用梯度更新到模型
            updated_model = copy.deepcopy(self.global_model)
            self.apply_gradient_to_model(updated_model, d, self.args.lr, initial_global_params)

            return updated_model
        else:
            # 如果没有遗忘客户端或没有保留客户端，使用普通联邦平均
            return self.fedavg_osd(client_models)

    def apply_gradient_to_model(self, model, gradient_vec, lr, initial_params):
        """将梯度向量应用到模型 - 按照FedOSD的更新规则"""
        start_idx = 0
        model_params = model.state_dict()
        updated_params = {}

        with torch.no_grad():
            for layer in model_params.keys():
                param_shape = model_params[layer].shape
                param_size = model_params[layer].numel()
                grad_slice = gradient_vec[start_idx:start_idx + param_size].view(param_shape)
                # 按照FedOSD的更新规则: new_params = initial_params - lr * gradient
                param_slice = initial_params[start_idx:start_idx + param_size].view(param_shape)
                updated_params[layer] = param_slice - lr * grad_slice
                start_idx += param_size

        # 加载更新后的参数
        model.load_state_dict(updated_params)

    def fedavg_osd(self, client_models):
        """联邦平均算法"""
        if len(client_models) == 0:
            return copy.deepcopy(self.global_model)

        avg_model = copy.deepcopy(client_models[0])
        for param in avg_model.parameters():
            param.data.zero_()

        for model in client_models:
            for avg_param, client_param in zip(avg_model.parameters(), model.parameters()):
                avg_param.data += client_param.data / len(client_models)

        return avg_model
