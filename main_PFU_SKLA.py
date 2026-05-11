import argparse
import copy
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from algs import pfu_skla
from dataset.generate_data import data_init
from utils import backdoor_attack, baizhanting_attack, erase_backdoor, model_init


def get_args():
    parser = argparse.ArgumentParser(description="PFU-SKLA")

    parser.add_argument("--model", type=str, default="CNN_Cifar100",
                        help="LeNet_FashionMNIST, CNN_Cifar10, CNN_Cifar100")
    parser.add_argument("--data_name", type=str, default="cifar100",
                        help="mnist, fashionmnist, cifar10, cifar100")
    parser.add_argument("--embedding", default="pre_trained", type=str)
    parser.add_argument("--word", default=False, type=bool)
    parser.add_argument("--distribution", default=True, type=bool, help="True means iid")
    parser.add_argument("--train_with_test", default=True, type=bool)
    parser.add_argument("--temperature", default=0.5, type=float)
    parser.add_argument("--max_checkpoints", default=3, type=int)

    parser.add_argument("--save_path", default="pfu_skla", type=str,
                        help="directory name used for checkpoints and logs")
    parser.add_argument("--lambda_ortho", type=float, default=0.1,
                        help="orthogonal regularization weight")
    parser.add_argument("--opl_lambda", type=float, default=0.1, help="OPL weight")
    parser.add_argument("--prox_lambda", type=float, default=0.1, help="proximal regularization weight")

    parser.add_argument("--pfu_skla_num_key_layers", type=int, default=2,
                        help="total number of selected key layers")
    parser.add_argument("--pfu_skla_encoder_topk", type=int, default=1,
                        help="top-k encoder layers kept by PFU-SKLA")
    parser.add_argument("--pfu_skla_classifier_topk", type=int, default=1,
                        help="top-k classifier layers kept by PFU-SKLA")

    parser.add_argument("--forget_paradigm", default="sample", type=str, help="client | class | sample")
    parser.add_argument("--paradigm", default="pfu_skla", type=str, help="algorithm name")
    parser.add_argument("--forget_client_idx", type=list, default=[0])
    parser.add_argument("--forget_class_idx", type=list, default=[0])
    parser.add_argument("--if_retrain", default=False, type=bool)
    parser.add_argument("--if_unlearning", default=False, type=bool)
    parser.add_argument("--baizhanting", default=True, type=bool)
    parser.add_argument("--backdoor", default=False, type=bool)
    parser.add_argument("--backdoor_frac", default=0.2, type=float)
    parser.add_argument("--MIT", default=True, type=bool, help="membership inference attack")
    parser.add_argument("--n_shadow", default=1, type=int)
    parser.add_argument("--cut_sample", default=1.0, type=float,
                        help="per-class sampling ratio per client when building select_part_sample")
    parser.add_argument("--relearn", default=True, type=bool)
    parser.add_argument("--save_normal_result", default=True, type=bool)

    parser.add_argument("--local_batch_size", default=50, type=int)
    parser.add_argument("--test_batch_size", default=50, type=int)

    parser.add_argument("--pretrain_global_epoch", default=100, type=int)
    parser.add_argument("--global_epoch", default=100, type=int)
    parser.add_argument("--local_epoch", default=1, type=int)
    parser.add_argument("--distill_epoch", default=10, type=int)
    parser.add_argument("--distill_pretrain_epoch", default=2, type=int)
    parser.add_argument("--fraction", default=1.0, type=float, help="client participation rate per round")
    parser.add_argument("--num_user", default=20, type=int)

    parser.add_argument("--niid", default=False, type=bool)
    parser.add_argument("--balance", default=True, type=bool)
    parser.add_argument("--partition", default="dir", type=str, help="pat | dir")
    parser.add_argument("--alpha", default=1, type=float, help="Dirichlet alpha")
    parser.add_argument("--proxy_frac", default=0.2, type=float)
    parser.add_argument("--seed", default=20, type=int)

    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.1)

    return parser.parse_args()


def set_random_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def relabel_forget_classes(loaders, args):
    rebuilt_loaders = []
    for loader in loaders:
        samples = []
        for data, target in loader:
            data_list = data.tolist()
            target_list = target.tolist()
            for idx, label in enumerate(target_list):
                if label in args.forget_class_idx:
                    label_pool = [i for i in range(args.num_classes) if i != label]
                    label = int(np.random.choice(label_pool))
                samples.append((torch.tensor(data_list[idx]), torch.tensor(label)))
        rebuilt_loaders.append(
            DataLoader(samples, batch_size=args.test_batch_size, shuffle=True, drop_last=True)
        )
    return rebuilt_loaders


def main():
    args = get_args()
    set_random_seed(args.seed)

    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", args.device)

    os.makedirs(os.path.join("save_model", args.save_path), exist_ok=True)
    os.makedirs(os.path.join("results", args.save_path, args.forget_paradigm), exist_ok=True)

    model = model_init(args).to(args.device)
    client_all_loaders, test_loaders, proxy_client_loaders, proxy_test_loaders = data_init(args)

    args.if_unlearning = False
    case = pfu_skla.PFUSKLA(args)

    if args.forget_paradigm == "client":
        client_train_loaders, client_test_loaders = baizhanting_attack(
            args, copy.deepcopy(client_all_loaders), copy.deepcopy(test_loaders)
        )
        proxy_train_loaders, proxy_eval_loaders = baizhanting_attack(
            args, copy.deepcopy(proxy_client_loaders), copy.deepcopy(proxy_test_loaders)
        )

        model, _, key_layers = case.train_normal_pfu_skla(
            model, client_train_loaders, client_test_loaders
        )
        args.if_unlearning = True
        _ = proxy_train_loaders, proxy_eval_loaders
        case.forget_client_train(
            copy.deepcopy(model), key_layers, copy.deepcopy(client_all_loaders), client_test_loaders
        )

    elif args.forget_paradigm == "class":
        model, _, key_layers = case.train_normal_pfu_skla(
            model, copy.deepcopy(client_all_loaders), test_loaders
        )
        args.if_unlearning = True

        class_forget_loaders = relabel_forget_classes(client_all_loaders, args)
        _ = relabel_forget_classes(proxy_client_loaders, args), proxy_test_loaders
        case.forget_class(copy.deepcopy(model), key_layers, class_forget_loaders, test_loaders)

    elif args.forget_paradigm == "sample":
        attack_train_loaders = backdoor_attack(args, copy.deepcopy(client_all_loaders))
        _ = backdoor_attack(args, copy.deepcopy(proxy_client_loaders))

        model, _, key_layers = case.train_normal_pfu_skla(
            model, attack_train_loaders, test_loaders
        )
        args.if_unlearning = True

        clean_client_loaders = erase_backdoor(args, copy.deepcopy(client_all_loaders))
        _ = erase_backdoor(args, copy.deepcopy(proxy_client_loaders))
        case.forget_sample(copy.deepcopy(model), key_layers, clean_client_loaders, test_loaders)
    else:
        raise ValueError(f"Unsupported forget_paradigm: {args.forget_paradigm}")


if __name__ == "__main__":
    main()
