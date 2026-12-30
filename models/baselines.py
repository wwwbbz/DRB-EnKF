"""Pure data-driven sequence baselines.

Models follow the interface expected by ``exp.exp_main.Exp_Main`` and return
normalized runoff/PET predictions.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _input_size(cfg):
    input_size = cfg.get("src_size", 5)
    if cfg.get("use_runoff", False):
        input_size += 1
    # The legacy CAMELS datasets append static attributes in
    # ``normalize_data`` regardless of the optional use_static flag.
    if cfg.get("forcing_type") not in ("united", "separated", "yr_u", "yr_s"):
        input_size += cfg.get("static_size", 0)
    elif cfg.get("use_static", True):
        input_size += cfg.get("static_size", 0)
    mark_sizes = {"s": 6, "t": 5, "h": 4, "d": 3, "b": 3, "w": 2, "m": 1, "a": 1}
    input_size += mark_sizes.get(str(cfg.get("freq", "d")).lower(), 3)
    return input_size


def _join_inputs(x_seq, x_seq_mark):
    x_seq = torch.nan_to_num(x_seq, nan=0.0)
    if x_seq_mark is None or x_seq_mark.shape[-1] == 0:
        return x_seq
    return torch.cat((x_seq, torch.nan_to_num(x_seq_mark, nan=0.0)), dim=-1)

# Lstm
class LSTM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden_size = cfg.get("hidden_size", cfg.get("d_model", 256))
        num_layers = cfg.get("lstm_layers", 2)
        dropout = cfg.get("dropout", 0.1)
        self.input_projection = nn.Linear(_input_size(cfg), hidden_size)
        self.encoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 2),
        )

    def forward(
        self,
        x_seq,
        x_seq_mark=None,
        train_x_mean=None,
        train_x_std=None,
        train_y_mean=None,
        train_y_std=None,
        **kwargs,
    ):
        del train_x_mean, train_x_std, train_y_mean, train_y_std, kwargs
        hidden, _ = self.encoder(self.input_projection(_join_inputs(x_seq, x_seq_mark)))
        output = self.head(hidden)
        return output[:, :, 0:1], output[:, :, 1:2]

# Transformer
class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d_model = cfg.get("d_model", 128)
        n_heads = cfg.get("n_heads", 4)
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.input_projection = nn.Linear(_input_size(cfg), d_model)
        self.position = nn.Parameter(
            torch.zeros(1, cfg["past_len"] + cfg["pred_len"], d_model)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=cfg.get("d_ff", 256),
            dropout=cfg.get("dropout", 0.1),
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.get("encoder_num", 3))
        self.head = nn.Linear(d_model, 2)

    def forward(
        self,
        x_seq,
        x_seq_mark=None,
        train_x_mean=None,
        train_x_std=None,
        train_y_mean=None,
        train_y_std=None,
        **kwargs,
    ):
        del train_x_mean, train_x_std, train_y_mean, train_y_std, kwargs
        inputs = self.input_projection(_join_inputs(x_seq, x_seq_mark))
        if inputs.shape[1] > self.position.shape[1]:
            raise ValueError(
                f"Input sequence length {inputs.shape[1]} exceeds "
                f"configured length {self.position.shape[1]}"
            )
        hidden = self.encoder(inputs + self.position[:, : inputs.shape[1]])
        output = self.head(hidden)
        return output[:, :, 0:1], output[:, :, 1:2]



# GRU
class GRU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden_size = cfg.get("hidden_size", cfg.get("d_model", 256))
        num_layers = cfg.get("gru_layers", 2)
        dropout = cfg.get("dropout", 0.1)

        self.input_projection = nn.Linear(_input_size(cfg), hidden_size)
        self.encoder = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 2),
        )

    def forward(
        self,
        x_seq,
        x_seq_mark=None,
        train_x_mean=None,
        train_x_std=None,
        train_y_mean=None,
        train_y_std=None,
        **kwargs,
    ):
        del train_x_mean, train_x_std, train_y_mean, train_y_std, kwargs
        inputs = self.input_projection(_join_inputs(x_seq, x_seq_mark))
        hidden, _ = self.encoder(inputs)
        output = self.head(hidden)
        return output[:, :, 0:1], output[:, :, 1:2]


# class _TCNBlock(nn.Module):
#     """Two-layer causal dilated convolution block with a residual connection."""

#     def __init__(self, channels, kernel_size, dilation, dropout):
#         super().__init__()
#         padding = (kernel_size - 1) * dilation

#         self.conv1 = nn.Conv1d(
#             channels, channels, kernel_size,
#             dilation=dilation,
#         )
#         self.norm1 = nn.LayerNorm(channels)
#         self.conv2 = nn.Conv1d(
#             channels, channels, kernel_size,
#             dilation=dilation,
#         )
#         self.norm2 = nn.LayerNorm(channels)
#         self.activation = nn.GELU()
#         self.dropout = nn.Dropout(dropout)
#         self.padding = padding

#     def _causal_conv(self, conv, x):
#         if self.padding:
#             x = F.pad(x, (self.padding, 0))
#         return conv(x)

#     def forward(self, x):
#         hidden = self._causal_conv(self.conv1, x).transpose(1, 2)
#         hidden = self.dropout(self.activation(self.norm1(hidden))).transpose(1, 2)

#         hidden = self._causal_conv(self.conv2, hidden).transpose(1, 2)
#         hidden = self.dropout(self.activation(self.norm2(hidden))).transpose(1, 2)
#         return self.activation(x + hidden)


# # TCN 
# class TCN(nn.Module):
#     def __init__(self, cfg):
#         super().__init__()
#         channels = cfg.get("d_model", cfg.get("hidden_size", 128))
#         num_layers = cfg.get("tcn_layers", 2)
#         kernel_size = cfg.get("tcn_kernel_size", 3)
#         dropout = cfg.get("dropout", 0.1)

#         if kernel_size < 1:
#             raise ValueError("tcn_kernel_size must be at least 1")

#         self.input_projection = nn.Linear(_input_size(cfg), channels)
#         self.network = nn.Sequential(
#             *[
#                 _TCNBlock(
#                     channels=channels,
#                     kernel_size=kernel_size,
#                     dilation=2 ** layer,
#                     dropout=dropout,
#                 )
#                 for layer in range(num_layers)
#             ]
#         )
#         self.head = nn.Linear(channels, 2)

#     def forward(
#         self,
#         x_seq,
#         x_seq_mark=None,
#         train_x_mean=None,
#         train_x_std=None,
#         train_y_mean=None,
#         train_y_std=None,
#         **kwargs,
#     ):
#         del train_x_mean, train_x_std, train_y_mean, train_y_std, kwargs
#         inputs = self.input_projection(_join_inputs(x_seq, x_seq_mark))
#         hidden = self.network(inputs.transpose(1, 2)).transpose(1, 2)
#         output = self.head(hidden)
#         return output[:, :, 0:1], output[:, :, 1:2]

class _TCNBlock(nn.Module):
    """Causal dilated convolution block.

    与原来相比：
    - 全程保持 [B, C, T] 布局，不做 transpose，避免连续化拷贝；
    - 用 GroupNorm 在通道维归一化，比 LayerNorm 更省内存；
    - 因果卷积只左侧补零，右侧不补，避免多余计算。
    """

    def __init__(self, channels, kernel_size, dilation, dropout):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size,
            dilation=dilation, padding=0,
        )
        self.norm1 = nn.GroupNorm(1, channels)   # 等价于 LayerNorm over C
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size,
            dilation=dilation, padding=0,
        )
        self.norm2 = nn.GroupNorm(1, channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def _causal_conv(self, conv, x):
        if self.padding > 0:
            x = F.pad(x, (self.padding, 0))   # 只左侧补零
        return conv(x)

    def forward(self, x):
        # x: [B, C, T]
        hidden = self._causal_conv(self.conv1, x)
        hidden = self.dropout(self.activation(self.norm1(hidden)))

        hidden = self._causal_conv(self.conv2, hidden)
        hidden = self.dropout(self.activation(self.norm2(hidden)))

        return self.activation(x + hidden)     # 残差连接


class TCN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        channels = cfg.get("d_model", cfg.get("hidden_size", 64))
        num_layers = cfg.get("tcn_layers", 3)
        kernel_size = cfg.get("tcn_kernel_size", 3)
        dropout = cfg.get("dropout", 0.1)

        if kernel_size < 1:
            raise ValueError("tcn_kernel_size must be at least 1")
        if num_layers < 1:
            raise ValueError("tcn_layers must be at least 1")

        self.seq_len = cfg.get("past_len", 12) + cfg.get("pred_len", 4)
        # 膨胀系数上限：保证最大 padding 不超过序列长度
        max_dilation = max(1, self.seq_len // max(1, kernel_size - 1))

        self.input_projection = nn.Linear(_input_size(cfg), channels)
        self.network = nn.Sequential(
            *[
                _TCNBlock(
                    channels=channels,
                    kernel_size=kernel_size,
                    dilation=min(2 ** layer, max_dilation),
                    dropout=dropout,
                )
                for layer in range(num_layers)
            ]
        )
        self.head = nn.Linear(channels, 2)

    def forward(
        self,
        x_seq,
        x_seq_mark=None,
        train_x_mean=None,
        train_x_std=None,
        train_y_mean=None,
        train_y_std=None,
        **kwargs,
    ):
        del train_x_mean, train_x_std, train_y_mean, train_y_std, kwargs
        # x_seq: [B, T, D] -> [B, T, C]
        inputs = self.input_projection(_join_inputs(x_seq, x_seq_mark))
        # [B, T, C] -> [B, C, T]，进入 TCN 卷积
        hidden = self.network(inputs.transpose(1, 2))
        # [B, C, T] -> [B, T, C]
        hidden = hidden.transpose(1, 2)
        output = self.head(hidden)
        return output[:, :, 0:1], output[:, :, 1:2]


class MLP(nn.Module):
    """Direct multi-step forecast from a flattened input window."""

    def __init__(self, cfg):
        super().__init__()
        hidden_size = cfg.get("mlp_hidden_size", cfg.get("d_model", 64))
        num_layers = cfg.get("mlp_layers", 2)
        dropout = cfg.get("dropout", 0.1)
        if hidden_size < 1 or num_layers < 1:
            raise ValueError("mlp_hidden_size and mlp_layers must be positive")

        self.sequence_length = cfg["past_len"] + cfg["pred_len"]
        self.pred_len = cfg["pred_len"]
        input_size = self.sequence_length * _input_size(cfg)
        layers = []
        for _ in range(num_layers):
            layers.extend((nn.Linear(input_size, hidden_size), nn.GELU(), nn.Dropout(dropout)))
            input_size = hidden_size
        layers.append(nn.Linear(input_size, self.pred_len * 2))
        self.network = nn.Sequential(*layers)

    def forward(
        self,
        x_seq,
        x_seq_mark=None,
        train_x_mean=None,
        train_x_std=None,
        train_y_mean=None,
        train_y_std=None,
        **kwargs,
    ):
        del train_x_mean, train_x_std, train_y_mean, train_y_std, kwargs
        inputs = _join_inputs(x_seq, x_seq_mark)
        if inputs.shape[1] != self.sequence_length:
            raise ValueError(
                f"MLP expects sequence length {self.sequence_length}, got {inputs.shape[1]}"
            )
        output = self.network(inputs.flatten(start_dim=1))
        output = output.reshape(inputs.shape[0], self.pred_len, 2)
        return output[:, :, 0:1], output[:, :, 1:2]


class CNN(nn.Module):
    """Causal 1D CNN for short-window runoff forecasting."""

    def __init__(self, cfg):
        super().__init__()
        channels = cfg.get("cnn_channels", cfg.get("d_model", 64))
        num_layers = cfg.get("cnn_layers", 2)
        kernel_size = cfg.get("cnn_kernel_size", 3)
        dropout = cfg.get("dropout", 0.1)
        if channels < 1 or num_layers < 1 or kernel_size < 1:
            raise ValueError("CNN channels, layers, and kernel size must be positive")

        self.pred_len = cfg["pred_len"]
        conv_layers = []
        in_channels = _input_size(cfg)
        for _ in range(num_layers):
            conv_layers.append(nn.Conv1d(in_channels, channels, kernel_size))
            in_channels = channels
        self.convolutions = nn.ModuleList(conv_layers)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(channels, 2)
        self.kernel_size = kernel_size

    def forward(
        self,
        x_seq,
        x_seq_mark=None,
        train_x_mean=None,
        train_x_std=None,
        train_y_mean=None,
        train_y_std=None,
        **kwargs,
    ):
        del train_x_mean, train_x_std, train_y_mean, train_y_std, kwargs
        inputs = _join_inputs(x_seq, x_seq_mark).transpose(1, 2)
        hidden = inputs
        for convolution in self.convolutions:
            hidden = F.pad(hidden, (self.kernel_size - 1, 0))
            hidden = self.dropout(self.activation(convolution(hidden)))
        output = self.head(hidden.transpose(1, 2)[:, -self.pred_len:, :])
        return output[:, :, 0:1], output[:, :, 1:2]
