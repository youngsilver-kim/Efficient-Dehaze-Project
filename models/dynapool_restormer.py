import torch
import torch.nn as nn
from einops import rearrange

class TokenReductionModule(nn.Module):
    def __init__(self, dim, keep_ratio=0.5):
        super().__init__()
        self.keep_ratio = keep_ratio
        # 중요도(Score)를 계산하는 가벼운 네트워크
        self.score_net = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, 1)
        )

    def forward(self, x):
        # x shape: [B, N, C]
        B, N, C = x.shape
        num_keep = int(N * self.keep_ratio)
        
        # 1. 각 토큰 중요도 계산
        scores = self.score_net(x).squeeze(-1) # [B, N]
        
        # 2. 상위 토큰 인덱스 추출
        _, keep_idx = torch.topk(scores, num_keep, dim=-1) # [B, num_keep]
        
        # 3. 중요 토큰만 Gather (연산량 감소의 핵심)
        keep_idx_expanded = keep_idx.unsqueeze(-1).expand(-1, -1, C)
        reduced_x = torch.gather(x, 1, keep_idx_expanded) # [B, num_keep, C]
        
        return reduced_x, keep_idx_expanded, x

class EfficientDehazeTransformer(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, dim=64, keep_ratio=0.5):
        super().__init__()
        # Feature 추출
        self.embedding = nn.Conv2d(in_channels, dim, kernel_size=3, padding=1)
        
        # 제안하는 핵심 모듈
        self.reduction = TokenReductionModule(dim, keep_ratio=keep_ratio)
        
        # (시뮬레이션용) 트랜스포머 블록 연산
        self.transformer_block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )
        
        # 복원 및 출력
        self.output = nn.Conv2d(dim, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        B, C, H, W = x.shape
        
        feat = self.embedding(x)
        feat_flat = rearrange(feat, 'b c h w -> b (h w) c')
        
        # 토큰 압축 (Token Reduction)
        reduced_feat, keep_idx, orig_feat = self.reduction(feat_flat)
        
        # 무거운 연산은 압축된 토큰에만 적용
        processed_feat = self.transformer_block(reduced_feat)
        
        # 원래 위치로 토큰 복원 (Scatter)
        restored_feat = orig_feat.scatter(1, keep_idx, processed_feat)
        
        out_feat = rearrange(restored_feat, 'b (h w) c -> b c h w', h=H, w=W)
        
        # Global Residual Learning
        out = self.output(out_feat) + x 
        
        return out