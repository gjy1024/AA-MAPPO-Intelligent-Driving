import torch
import torch.nn as nn
from algorithms.utils.util import init, get_clones

class MLPBase(nn.Module):
    """
    AA-MAPPO 核心网络层，支持消融实验开关
    """
    def __init__(self, args, obs_shape, cat_self=True, attn_internal=False):
        super(MLPBase, self).__init__()
        self._use_feature_normalization = args.use_feature_normalization
        self._use_orthogonal = args.use_orthogonal
        self._use_ReLU = args.use_ReLU
        self._stacked_frames = args.stacked_frames
        self._layer_N = args.layer_N
        self.hidden_size = args.hidden_size
        
        # 接收外部传入的 Attention 开关
        self.use_attention = getattr(args, 'use_attention', True)

        obs_dim = obs_shape[0] * self._stacked_frames

        if self._use_feature_normalization:
            self.feature_norm = nn.LayerNorm(obs_dim)

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        self.fc1 = nn.Sequential(
            init_(nn.Linear(obs_dim, self.hidden_size)),
            nn.ReLU() if self._use_ReLU else nn.Tanh()
        )

        # 核心消融：如果开启Attention才初始化注意力层
        if self.use_attention:
            self.attention = nn.MultiheadAttention(embed_dim=self.hidden_size, num_heads=4, batch_first=True)
            self.attn_norm = nn.LayerNorm(self.hidden_size)

        self.mlp = nn.Sequential()
        for i in range(self._layer_N - 1):
            self.mlp.add_module(f"fc_{i}", init_(nn.Linear(self.hidden_size, self.hidden_size)))
            self.mlp.add_module(f"act_{i}", nn.ReLU() if self._use_ReLU else nn.Tanh())

    def forward(self, x):
        if self._use_feature_normalization:
            x = self.feature_norm(x)

        x = self.fc1(x)

        # ================== 注意力消融逻辑 ==================
        if self.use_attention:
            x_attn = x.unsqueeze(1) 
            attn_out, _ = self.attention(x_attn, x_attn, x_attn)
            x = self.attn_norm(x + attn_out.squeeze(1))
        # ====================================================

        x = self.mlp(x)
        return x