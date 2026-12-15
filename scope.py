# # ----------------------------------------------#
# # Pro    : SCOPE
# # File   : reprojection.py
# # Date   : 2023/4/17
# # Author : Qing Wu                        
# # Email  : wuqing@shanghaitech.edu.cn        
# # ----------------------------------------------#
# import SimpleITK as sitk
# import numpy as np
# import torch
# import dataset
# import tinycudann as tcnn
# import commentjson as json
# from torch.utils import data
# from torch.optim import lr_scheduler


# def train(config_path):

#     # config
#     # ------------------------------------
#     with open(config_path) as config_file:
#         config = json.load(config_file)

#     sv_sino_in_path = config["file"]["sv_sino_in_path"]
#     dv_sino_out_path = config["file"]["dv_sino_out_path"]
#     model_path = config["file"]["model_path"]
#     num_sv, num_dv, L = config["file"]["num_sv"], config["file"]["num_dv"], config["file"]["L"]

#     lr = config["train"]["lr"]
#     epoch = config["train"]["epoch"]
#     gpu = config["train"]["gpu"]
#     summary_epoch = config["train"]["summary_epoch"]
#     sample_N = config["train"]["sample_N"]
#     batch_size = config["train"]["batch_size"]

#     # data
#     # ------------------------------------
#     train_loader = data.DataLoader(
#         dataset=dataset.TrainData(sin_path=sv_sino_in_path, theta=num_sv, sample_N=sample_N),
#         batch_size=batch_size,
#         shuffle=True
#     )

#     # model & optimizer
#     # ------------------------------------
#     DEVICE = torch.device('cuda:{}'.format(str(gpu) if torch.cuda.is_available() else 'cpu'))

#     l1_loss_function = torch.nn.L1Loss()  # L1 Loss
#     SCOPE = tcnn.NetworkWithInputEncoding(n_input_dims=2, n_output_dims=1,
#                                           encoding_config=config["encoding"],
#                                           network_config=config["network"]).to(DEVICE)
#     optimizer = torch.optim.Adam(params=SCOPE.parameters(), lr=lr)
#     scheduler = lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.5)

#     # train
#     # ------------------------------------
#     for e in range(epoch):
#         SCOPE.train()
#         loss_train = 0
#         for i, (ray_sample, projection_l_sample) in enumerate(train_loader):
#             # the sampled rays and the corresponding projections
#             ray_sample = ray_sample.to(DEVICE).float().view(-1, 2)  # (N, sample_N, L, 2)
#             projection_l_sample = projection_l_sample.to(DEVICE).float()  # (N, sample_N)
#             # forward
#             pre_intensity = SCOPE(ray_sample).view(batch_size, sample_N, L, 1)  # (N, sample_N, L, 1)
#             projection_l_sample_pre = torch.sum(pre_intensity, dim=2)  # (N, sample_N, 1, 1)
#             # reshape
#             projection_l_sample_pre = projection_l_sample_pre.squeeze(-1).squeeze(-1)  # (N, sample_N)
#             # compute loss
#             loss = l1_loss_function(projection_l_sample_pre, 
#                                     projection_l_sample.to(projection_l_sample_pre.dtype))
#             # backward
#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()
#             # record and print loss
#             loss_train += loss.item()
#         scheduler.step()
#         print('{}, (TRAIN0) Epoch[{}/{}], Lr:{}, Loss:{:.6f}'.
#               format(num_sv, e + 1, epoch, scheduler.get_last_lr()[0], loss_train/len(train_loader)))

#         if (e + 1) % summary_epoch == 0:
#             torch.save(SCOPE.state_dict(), model_path)



# def reprojection(config_path):

#     # config
#     # ------------------------------------
#     with open(config_path) as config_file:
#         config = json.load(config_file)

#     sv_sino_in_path = config["file"]["sv_sino_in_path"]
#     dv_sino_out_path = config["file"]["dv_sino_out_path"]
#     model_path = config["file"]["model_path"]
#     num_sv, num_dv, L = config["file"]["num_sv"], config["file"]["num_dv"], config["file"]["L"]
#     scale = int(num_dv/num_sv)
#     batch_size = config["train"]["batch_size"]
#     gpu = config["train"]["gpu"]
    
#     # dataloader
#     # ------------------------------------
#     test_loader = data.DataLoader(
#         dataset=dataset.TestData(theta=num_dv, L=L),
#         batch_size=batch_size,
#         shuffle=False
#     )

#     # model
#     # ------------------------------------
#     DEVICE = torch.device('cuda:{}'.format(str(gpu) if torch.cuda.is_available() else 'cpu'))
#     SCOPE = tcnn.NetworkWithInputEncoding(n_input_dims=2, n_output_dims=1,
#                                           encoding_config=config["encoding"],
#                                           network_config=config["network"]).to(DEVICE)
#     SCOPE.load_state_dict(torch.load(model_path))


#     # reprojetion
#     # ------------------------------------
#     sin_pre = np.zeros(shape=(num_dv, L))
#     with torch.no_grad():
#         SCOPE.eval()
#         for i, (ray_sample) in enumerate(test_loader):
#             print(i, len(test_loader))
#             # all the parallel rays from each view
#             ray_sample = ray_sample.to(DEVICE).float().view(-1, 2)  # (N, L, L, 2)
#             # forward
#             pre_intensity = SCOPE(ray_sample).view(-1, L, L, 1)  # (N, L, L, 1)
#             # projection i.e, Equ. 2
#             projection_l_sample_pre = torch.sum(pre_intensity, dim=2)  # (N, L, 1, 1)
#             # reshape and store
#             projection_l_sample_pre = projection_l_sample_pre.squeeze(-1).squeeze(-1)  # (N, L)
#             temp = projection_l_sample_pre.cpu().detach().float().numpy()
#             if i == 0:
#                 sin_pre = temp
#             else:
#                 sin_pre = np.concatenate((sin_pre, temp), axis=0)

#     # data consistency
#     sin_original = sitk.GetArrayFromImage(sitk.ReadImage(sv_sino_in_path))
#     k = 0
#     for i in range(len(sin_pre)):
#         if i % scale == 0:
#             sin_pre[i, :] = sin_original[k, :]
#             k = k + 1
#     # write dense-view sinogram and model
#     sin_pre = sitk.GetImageFromArray(sin_pre)
#     sitk.WriteImage(sin_pre, '{}/{}_sino_pre.nii'.format(dv_sino_out_path, num_dv))






# ----------------------------------------------#
# Pro    : SCOPE
# File   : scope.py
# Date   : 2023/4/17
# Author : Qing Wu
# Email  : wuqing@shanghaitech.edu.cn
# ----------------------------------------------#
import math
import SimpleITK as sitk
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import dataset
from torch.utils import data
from torch.optim import lr_scheduler

try:
    import commentjson as json
except ImportError:
    import json


class PureTorchHashEncoding2D(nn.Module):
    """纯 PyTorch 实现的 2D 多分辨率哈希网格编码（按层动态分配，对齐 tiny-cuda-nn 显存行为）"""

    def __init__(self, encoding_config: dict | None = None, coord_range: tuple[float, float] = (-1.45, 1.45)):
        super().__init__()
        cfg = encoding_config or {}
        self.n_levels = int(cfg.get("n_levels", 8))
        self.n_features_per_level = int(cfg.get("n_features_per_level", 8))
        self.log2_hashmap_size = int(cfg.get("log2_hashmap_size", 24))
        self.hashmap_size = 1 << self.log2_hashmap_size
        self.base_resolution = float(cfg.get("base_resolution", 2))
        self.coord_min, self.coord_max = coord_range

        if "per_level_scale" in cfg:
            self.per_level_scale = float(cfg.get("per_level_scale", 2.0))
        elif "max_resolution" in cfg and self.n_levels > 1:
            max_res = float(cfg["max_resolution"])
            self.per_level_scale = math.exp(
                (math.log(max_res) - math.log(self.base_resolution)) / (self.n_levels - 1)
            )
        else:
            self.per_level_scale = 2.0

        # 按层计算实际网格分辨率与表长：顶点数 <= T 时直接用密集表，避免无谓的巨型显存占用
        self.level_res_float = []
        self.level_grid_res = []
        self.level_table_sizes = []
        self.embeddings = nn.ModuleList()

        for lvl in range(self.n_levels):
            res_f = self.base_resolution * (self.per_level_scale ** lvl)
            grid_res = int(math.ceil(res_f))
            table_size = min((grid_res + 1) ** 2, self.hashmap_size)

            self.level_res_float.append(res_f)
            self.level_grid_res.append(grid_res)
            self.level_table_sizes.append(table_size)

            emb = nn.Embedding(table_size, self.n_features_per_level)
            nn.init.uniform_(emb.weight, a=-1e-4, b=1e-4)
            self.embeddings.append(emb)

        # 常用空间哈希大质数
        self.register_buffer("primes", torch.tensor([1, 2654435761], dtype=torch.int64))

    @property
    def out_dim(self) -> int:
        return self.n_levels * self.n_features_per_level

    def _index_coords(self, coords_int: torch.Tensor, grid_res: int, table_size: int) -> torch.Tensor:
        # coords_int: (..., 2) int64
        # 顶点数未超过哈希表上限时，直接线性映射（零冲突）
        if (grid_res + 1) ** 2 <= table_size:
            return coords_int[..., 0] * (grid_res + 1) + coords_int[..., 1]
        hashed = (coords_int * self.primes).sum(dim=-1)
        return torch.bitwise_xor(hashed, torch.bitwise_right_shift(hashed, 16)) % table_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N_pts, 2)
        span = max(self.coord_max - self.coord_min, 1e-8)
        x_norm = ((x - self.coord_min) / span).clamp(0.0, 1.0 - 1e-6)

        level_outputs = []
        for lvl in range(self.n_levels):
            res_f = self.level_res_float[lvl]
            grid_res = self.level_grid_res[lvl]
            table_size = self.level_table_sizes[lvl]

            scaled = x_norm * res_f

            x0 = torch.floor(scaled[:, 0]).to(torch.int64).clamp(0, grid_res)
            y0 = torch.floor(scaled[:, 1]).to(torch.int64).clamp(0, grid_res)
            x1 = (x0 + 1).clamp(0, grid_res)
            y1 = (y0 + 1).clamp(0, grid_res)

            wx = (scaled[:, 0] - x0.to(scaled.dtype)).unsqueeze(-1)
            wy = (scaled[:, 1] - y0.to(scaled.dtype)).unsqueeze(-1)

            c00 = torch.stack([x0, y0], dim=-1)
            c10 = torch.stack([x1, y0], dim=-1)
            c01 = torch.stack([x0, y1], dim=-1)
            c11 = torch.stack([x1, y1], dim=-1)

            f00 = self.embeddings[lvl](self._index_coords(c00, grid_res, table_size))
            f10 = self.embeddings[lvl](self._index_coords(c10, grid_res, table_size))
            f01 = self.embeddings[lvl](self._index_coords(c01, grid_res, table_size))
            f11 = self.embeddings[lvl](self._index_coords(c11, grid_res, table_size))

            f0 = f00 * (1.0 - wx) + f10 * wx
            f1 = f01 * (1.0 - wx) + f11 * wx
            feat = f0 * (1.0 - wy) + f1 * wy
            level_outputs.append(feat)

        return torch.cat(level_outputs, dim=-1)


class PureTorchNetworkWithInputEncoding(nn.Module):
    """等价替代 tcnn.NetworkWithInputEncoding(n_input_dims=2, n_output_dims=1, ...)"""

    def __init__(
        self,
        n_input_dims: int = 2,
        n_output_dims: int = 1,
        encoding_config: dict | None = None,
        network_config: dict | None = None,
    ):
        super().__init__()
        if n_input_dims != 2:
            raise ValueError(f"当前纯 PyTorch 编码仅实现 2D 输入，收到 n_input_dims={n_input_dims}")

        net_cfg = network_config or {}
        hidden_dim = int(net_cfg.get("n_neurons", 64))
        n_hidden_layers = int(net_cfg.get("n_hidden_layers", 2))
        out_act = str(net_cfg.get("output_activation", "None")).lower()

        self.encoder = PureTorchHashEncoding2D(encoding_config=encoding_config)

        layers: list[nn.Module] = []
        in_features = self.encoder.out_dim
        for _ in range(n_hidden_layers):
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, n_output_dims))

        # 对齐 config.json 中的 output_activation
        if out_act == "sigmoid":
            layers.append(nn.Sigmoid())
        elif out_act == "relu":
            layers.append(nn.ReLU(inplace=True))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc = self.encoder(x)
        return self.mlp(enc)


def build_scope_model(config: dict, device: torch.device) -> nn.Module:
    return PureTorchNetworkWithInputEncoding(
        n_input_dims=2,
        n_output_dims=1,
        encoding_config=config.get("encoding", {}),
        network_config=config.get("network", {}),
    ).to(device)


def train(config_path):
    # config
    # ------------------------------------
    with open(config_path) as config_file:
        config = json.load(config_file)

    sv_sino_in_path = config["file"]["sv_sino_in_path"]
    dv_sino_out_path = config["file"]["dv_sino_out_path"]
    model_path = config["file"]["model_path"]
    num_sv, num_dv, L = config["file"]["num_sv"], config["file"]["num_dv"], config["file"]["L"]

    lr = config["train"]["lr"]
    epoch = config["train"]["epoch"]
    gpu = config["train"]["gpu"]
    summary_epoch = config["train"]["summary_epoch"]
    sample_N = config["train"]["sample_N"]
    batch_size = config["train"]["batch_size"]

    # data
    # ------------------------------------
    train_loader = data.DataLoader(
        dataset=dataset.TrainData(sin_path=sv_sino_in_path, theta=num_sv, sample_N=sample_N),
        batch_size=batch_size,
        shuffle=True,
    )

    # model & optimizer
    # ------------------------------------
    DEVICE = torch.device("cuda:{}".format(str(gpu) if torch.cuda.is_available() else "cpu"))

    l1_loss_function = torch.nn.L1Loss()  # L1 Loss
    SCOPE = build_scope_model(config, DEVICE)
    optimizer = torch.optim.Adam(params=SCOPE.parameters(), lr=lr)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.5)

    # train
    # ------------------------------------
    epoch_pbar = tqdm(
        range(epoch),
        desc=f"{num_sv} | Total",
        position=0,
        ncols=100,
    )
    for e in epoch_pbar:
        SCOPE.train()
        loss_train = 0.0
        batch_pbar = tqdm(
            train_loader,
            desc=f"Epoch [{e + 1}/{epoch}]",
            position=1,
            leave=False,
            ncols=100,
        )
        for i, (ray_sample, projection_l_sample) in enumerate(batch_pbar):
            ray_sample = ray_sample.to(DEVICE).float().view(-1, 2)  # (N, sample_N, L, 2)
            projection_l_sample = projection_l_sample.to(DEVICE).float()  # (N, sample_N)
            
            
            # ===== debug =====
            if e == 0 and i == 0:
                tqdm.write(
                    f"[DEBUG] ray_sample min/max: {ray_sample.min().item():.4f} / {ray_sample.max().item():.4f}"
                )
                tqdm.write(
                    f"[DEBUG] proj min/max: {projection_l_sample.min().item():.4f} / {projection_l_sample.max().item():.4f}"
                )
            # ====================
            
            
            # forward
            pre_intensity = SCOPE(ray_sample).view(-1, sample_N, L, 1)  # (N, sample_N, L, 1)
            projection_l_sample_pre = torch.sum(pre_intensity, dim=2)  # (N, sample_N, 1, 1)
            # reshape
            projection_l_sample_pre = projection_l_sample_pre.squeeze(-1).squeeze(-1)  # (N, sample_N)
            # compute loss
            loss = l1_loss_function(
                projection_l_sample_pre,
                projection_l_sample.to(projection_l_sample_pre.dtype),
            )
            # backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # record and update batch progress bar
            loss_val = loss.item()
            loss_train += loss_val
            batch_pbar.set_postfix(
                batch_loss=f"{loss_val:.4f}",
                avg_loss=f"{loss_train / (i + 1):.4f}",
            )

        scheduler.step()
        avg_epoch_loss = loss_train / len(train_loader)
        current_lr = scheduler.get_last_lr()[0]

        # 更新外层总进度条
        epoch_pbar.set_postfix(
            loss=f"{avg_epoch_loss:.6f}",
            lr=f"{current_lr:.6f}",
        )

        # 按需打印日志（这里设为每 10 代打印一次，想每代都打印去掉 if 判断即可）
        if (e + 1) % 10 == 0 or e == 0:
            tqdm.write(
                "{}, (TRAIN0) Epoch[{}/{}], Lr:{}, Loss:{:.6f}".format(
                    num_sv, e + 1, epoch, current_lr, avg_epoch_loss
                )
            )

        if (e + 1) % summary_epoch == 0:
            torch.save(SCOPE.state_dict(), model_path)


def reprojection(config_path):
    # config
    # ------------------------------------
    with open(config_path) as config_file:
        config = json.load(config_file)

    sv_sino_in_path = config["file"]["sv_sino_in_path"]
    dv_sino_out_path = config["file"]["dv_sino_out_path"]
    model_path = config["file"]["model_path"]
    num_sv, num_dv, L = config["file"]["num_sv"], config["file"]["num_dv"], config["file"]["L"]
    scale = int(num_dv / num_sv)
    batch_size = config["train"]["batch_size"]
    gpu = config["train"]["gpu"]

    # dataloader
    # ------------------------------------
    test_loader = data.DataLoader(
        dataset=dataset.TestData(theta=num_dv, L=L),
        batch_size=batch_size,
        shuffle=False,
    )

    # model
    # ------------------------------------
    DEVICE = torch.device("cuda:{}".format(str(gpu) if torch.cuda.is_available() else "cpu"))
    SCOPE = build_scope_model(config, DEVICE)
    SCOPE.load_state_dict(torch.load(model_path, map_location=DEVICE))

    # reprojetion
    # ------------------------------------
    sin_pre = np.zeros(shape=(num_dv, L))
    with torch.no_grad():
        SCOPE.eval()
        for i, (ray_sample) in enumerate(test_loader):
            print(i, len(test_loader))
            ray_sample = ray_sample.to(DEVICE).float().view(-1, 2)  # (N, L, L, 2)
            pre_intensity = SCOPE(ray_sample).view(-1, L, L, 1)  # (N, L, L, 1)
            projection_l_sample_pre = torch.sum(pre_intensity, dim=2)  # (N, L, 1, 1)
            projection_l_sample_pre = projection_l_sample_pre.squeeze(-1).squeeze(-1)  # (N, L)
            temp = projection_l_sample_pre.cpu().detach().float().numpy()
            if i == 0:
                sin_pre = temp
            else:
                sin_pre = np.concatenate((sin_pre, temp), axis=0)

    # data consistency
    sin_original = sitk.GetArrayFromImage(sitk.ReadImage(sv_sino_in_path))
    k = 0
    for i in range(len(sin_pre)):
        if i % scale == 0:
            sin_pre[i, :] = sin_original[k, :]
            k = k + 1
    # write dense-view sinogram and model
    sin_pre = sitk.GetImageFromArray(sin_pre)
    sitk.WriteImage(sin_pre, "{}/{}_sino_pre.nii".format(dv_sino_out_path, num_dv))