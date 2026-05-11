#!/usr/bin/env python
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()

    @staticmethod
    def split_weight_name(name):
        if ('weight' in name) or ('bias' in name):
            return ''.join(name.split('.')[:-1])
        return name

    def save_params(self):
        for param_name, param in self.named_parameters():
            if 'alpha' in param_name or 'beta' in param_name:
                continue
            _buff_param_name = param_name.replace('.', '__')
            self.register_buffer(_buff_param_name, param.data.clone())

    def compute_diff(self):
        diff_mean = dict()
        for param_name, param in self.named_parameters():
            layer_name = self.split_weight_name(param_name)
            _buff_param_name = param_name.replace('.', '__')
            old_param = getattr(self, _buff_param_name, 0.0)
            diff = (param - old_param) ** 2
            diff = diff.sum()
            total_num = 1
            for s in param.shape:
                total_num *= int(s)
            diff /= total_num
            diff_mean[layer_name] = diff
        return diff_mean

    def remove_grad(self, name=''):
        for param_name, param in self.named_parameters():
            if name in param_name:
                param.requires_grad = False

def _discover_classifier_modules(model: nn.Module, num_classes: int):
    candidate_by_out = []
    candidate_by_name = []
    last_linear = None
    last_linear_name = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_linear = module
            last_linear_name = name
            if getattr(module, 'out_features', None) == num_classes:
                candidate_by_out.append(name)
            lname = name.lower()
            if any(tag in lname for tag in ['classifier', 'fc', 'head']):
                candidate_by_name.append(name)
    if len(candidate_by_out) > 0:
        return [candidate_by_out[-1]]
    if len(candidate_by_name) > 0:
        return [candidate_by_name[-1]]
    if last_linear_name is not None:
        return [last_linear_name]
    return []

class Lora(nn.Module):
    def __init__(self, args, base_model: nn.Module, target_modules=None):
        """
        Lightweight LoRA wrapper.

        If `target_modules` is provided, LoRA adapters are only attached to the
        specified module names. This is used by PFU-SKLA to build sparse
        forgetting adapters on a subset of sensitive layers (L_f).
        Otherwise, we fall back to the original heuristic based on
        `args.paradigm` and `args.data_name`.
        """
        super(Lora, self).__init__()
        self.args = args
        self.base_model = base_model

        # When caller passes an explicit target_modules (e.g., PFU-SKLA key
        # layers), use it directly.
        if target_modules is None:
            if getattr(args, 'paradigm', '') in ['fused_classifier', 'fused_class_orthloss',
                                                 'erpfu_noWOR']:
                target_modules = _discover_classifier_modules(base_model, getattr(args, 'num_classes', None) or 0)
                if len(target_modules) == 0:
                    raise RuntimeError("Failed to locate a classifier nn.Linear to attach LoRA.")
            elif args.paradigm == 'ERPFU_noSCT':
                if args.data_name == 'cifar10':
                    target_modules = ["layer4.0.conv2", "layer4.1.conv1", "layer4.1.conv2"]
            else:
                if args.data_name == 'cifar10':
                    target_modules = ["layer4.0.conv2", "layer4.1.conv1", "layer4.1.conv2"]
                elif args.data_name == 'cifar100':
                    target_modules = ["layer4.0.conv2", "layer4.1.conv1", "layer4.1.conv2"]
                elif args.data_name == 'fashionmnist':
                    target_modules = ['conv1']
                elif args.data_name == 'adult':
                    target_modules = ['fc3']
                elif args.data_name == 'text':
                    target_modules = ["encoder.layer.11.output.dense"]

        print('target_modules', target_modules)
        config = LoraConfig(
            r = getattr(args, 'lora_r', 16),
            lora_alpha = getattr(args, 'lora_alpha', 32),
            target_modules = target_modules,
            lora_dropout = getattr(args, 'lora_dropout', 0.1),
            bias = "none",
        )
        self.lora_model = get_peft_model(base_model, config)
        for name, param in self.lora_model.named_parameters():
            if 'lora_' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    def forward(self, *args, **kwargs):
        return self.lora_model(*args, **kwargs)
