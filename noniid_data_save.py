import pickle
import torch.utils.data as data

def save_dataloaders_info(
    client_all_loaders, test_loaders, proxy_client_loaders, proxy_test_loaders,
    save_path="dataloaders_info_cifar10.pkl"
):
    """
    保存数据加载器的核心信息（dataset + 加载参数）
    :param client_all_loaders: 客户端训练加载器列表
    :param test_loaders: 测试加载器
    :param proxy_client_loaders: 代理客户端加载器列表
    :param proxy_test_loaders: 代理测试加载器
    :param save_path: 保存文件路径
    """
    # 定义函数：提取单个 DataLoader 的核心信息
    def extract_loader_info(loader):
        if isinstance(loader, list):  # 若为加载器列表（如 client_all_loaders）
            return [extract_loader_info(l) for l in loader]
        # 提取加载参数（仅保留构造 DataLoader 所需的关键参数）
        loader_kwargs = {
            "batch_size": loader.batch_size,
            # "shuffle": loader.shuffle,
            "num_workers": loader.num_workers,
            "pin_memory": loader.pin_memory,
            "drop_last": loader.drop_last
        }
        return {
            "dataset": loader.dataset,  # 数据集对象（需支持序列化）
            "loader_kwargs": loader_kwargs  # 加载参数
        }

    # 提取所有加载器的信息
    dataloaders_info = {
        "client_all": extract_loader_info(client_all_loaders),
        "test": extract_loader_info(test_loaders),
        "proxy_client": extract_loader_info(proxy_client_loaders),
        "proxy_test": extract_loader_info(proxy_test_loaders)
    }

    # 用 pickle 保存（二进制格式，支持数据集对象序列化）
    with open(save_path, "wb") as f:
        pickle.dump(dataloaders_info, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"数据加载器信息已保存至 {save_path}")

def load_dataloaders(save_path="dataloaders_info_cifar100.pkl"):
    """
    从保存的文件中加载信息，重构数据加载器
    :param save_path: 保存文件路径
    :return: client_all_loaders, test_loaders, proxy_client_loaders, proxy_test_loaders
    """
    # 加载保存的信息
    with open(save_path, "rb") as f:
        dataloaders_info = pickle.load(f)

    # 定义函数：从信息重构单个 DataLoader
    def reconstruct_loader(info):
        if isinstance(info, list):  # 若为加载器列表
            return [reconstruct_loader(i) for i in info]
        # 从 dataset 和 loader_kwargs 重构 DataLoader
        return data.DataLoader(
            dataset=info["dataset"],
            **info["loader_kwargs"]  # 解包加载参数
        )

    # 重构所有加载器
    client_all_loaders = reconstruct_loader(dataloaders_info["client_all"])
    test_loaders = reconstruct_loader(dataloaders_info["test"])
    proxy_client_loaders = reconstruct_loader(dataloaders_info["proxy_client"])
    proxy_test_loaders = reconstruct_loader(dataloaders_info["proxy_test"])

    print(f"数据加载器已从 {save_path} 重构完成")
    return client_all_loaders, test_loaders, proxy_client_loaders, proxy_test_loaders

