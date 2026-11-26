import torch
from torch import nn
from torch.nn import functional as F


class Captioner(nn.Module):
    def __init__(self, vocab_size, embedding_dim=256, hidden_dim=256, channels=512):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.project = nn.Linear(channels, hidden_dim)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(embedding_dim, hidden_dim, num_layers=1, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def initial_hidden(self, features):
        return torch.tanh(self.project(self.pool(features).flatten(1))).unsqueeze(0)

    def forward(self, features, input_tokens):
        # 输入 [START,w1,w2,...]；训练标签为 [w1,w2,...,END]。
        states, _ = self.gru(self.embedding(input_tokens), self.initial_hidden(features))
        return self.output(states)

    @torch.no_grad()
    def greedy(self, features, start_id=1, end_id=2, max_length=40):
        hidden = self.initial_hidden(features)
        token = torch.full((features.size(0), 1), start_id, dtype=torch.long, device=features.device)
        finished = torch.zeros(features.size(0), dtype=torch.bool, device=features.device)
        generated = []
        # 最多执行 max_length 次预测（含可能的 END），每个样本单独维护结束状态。
        for _ in range(max_length):
            state, hidden = self.gru(self.embedding(token), hidden)
            logits = self.output(state[:, -1])
            logits[:, 0] = -torch.inf  # PAD 和 START 不能出现在内容中
            logits[:, start_id] = -torch.inf
            next_token = logits.argmax(-1)
            next_token = torch.where(finished, end_id, next_token)
            generated.append(next_token)
            finished |= next_token.eq(end_id)
            token = next_token.unsqueeze(1)
            if finished.all():
                break
        return torch.stack(generated, dim=1)


class MaskGuidedSelfAttentionBlock(nn.Module):
    """64 空间视觉 Token 自注意力，可选注入检测变化概率偏置（借鉴 SparseFocus + CoDeRNet）。"""

    def __init__(self, dim=256, num_heads=4, dropout=0.1, mask_guided=True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError('hidden_dim 必须能被 num_heads 整除')
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.mask_guided = mask_guided

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        if mask_guided:
            self.alpha = nn.Parameter(torch.tensor(1.0))

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, change_prob_tokens=None):
        # x: [B, N, D]；change_prob_tokens: 每个视觉 token 的变化概率 [B, N]（兼容旧的 [B, 1, 8, 8]）或 None
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = (q @ k.transpose(-2, -1)) * self.scale
        if self.mask_guided and change_prob_tokens is not None:
            if change_prob_tokens.dim() == 4:
                change_prob_tokens = change_prob_tokens.flatten(1)
            bias = self.alpha * change_prob_tokens[:, None, None, :]  # [B, 1, 1, N]
            scores = scores + bias
        attn = scores.softmax(dim=-1)
        out = (self.attn_drop(attn) @ v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj_drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x, attn


class AttentionCaptioner(nn.Module):
    """支持 2D 位置编码 + 3类语义概率注入 + 视觉/Mask-Guided Self-Attention + GRU 或 2 层轻量 Transformer Decoder。

    ms_channels 不为 None 时启用「多尺度描述记忆」：把检测解码器的浅层特征（如 1/8）池化成
    ms_grid x ms_grid 的额外视觉 token，与 Stage-4 的 8x8 token 拼接后共同参与 Self-Attention
    与解码，弥补仅用 1/32 特征时小目标变化不可见的问题（Detection -> Caption 信息交互）。
    """

    def __init__(self, vocab_size, embedding_dim=256, hidden_dim=256, channels=512,
                 decoder_type='gru', use_self_attn=True, mask_guided=True,
                 semantic_prob_inject=False, num_semantic_classes=3,
                 num_attn_layers=1, num_heads=4, num_decoder_layers=2,
                 dropout=0.1, max_seq_len=128, ms_channels=None, ms_grid=16):
        super().__init__()
        if decoder_type not in ('gru', 'transformer'):
            raise ValueError(f'未知的 caption_decoder: {decoder_type}')
        self.decoder_type = decoder_type
        self.use_self_attn = use_self_attn
        self.mask_guided = mask_guided
        self.semantic_prob_inject = semantic_prob_inject
        self.hidden_dim = hidden_dim
        self.use_multiscale = ms_channels is not None
        self.ms_grid = ms_grid

        self.grid_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.vis_proj = nn.Linear(channels, hidden_dim)
        self.pos_embed_2d = nn.Parameter(torch.randn(1, 64, hidden_dim) * 0.02)
        if self.use_multiscale:
            if ms_grid < 1:
                raise ValueError('caption_ms_grid 必须为正')
            # 平均池化保留区域整体语义，最大池化保留小目标的强响应，两者相加
            self.ms_avg_pool = nn.AdaptiveAvgPool2d((ms_grid, ms_grid))
            self.ms_max_pool = nn.AdaptiveMaxPool2d((ms_grid, ms_grid))
            self.ms_proj = nn.Linear(ms_channels, hidden_dim)
            self.ms_pos_embed = nn.Parameter(torch.randn(1, ms_grid * ms_grid, hidden_dim) * 0.02)
            self.ms_level_embed = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        if semantic_prob_inject:
            self.sem_prob_proj = nn.Linear(num_semantic_classes, hidden_dim)
        self.vis_drop = nn.Dropout(dropout)

        if use_self_attn:
            self.attn_blocks = nn.ModuleList([
                MaskGuidedSelfAttentionBlock(hidden_dim, num_heads, dropout, mask_guided)
                for _ in range(num_attn_layers)
            ])
        else:
            self.attn_blocks = nn.ModuleList()

        self.token_pool_score = nn.Linear(hidden_dim, 1)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(dropout)

        if decoder_type == 'gru':
            self.gru = nn.GRU(embedding_dim, hidden_dim, num_layers=1, batch_first=True)
            self.output = nn.Linear(hidden_dim, vocab_size)
        else:
            if embedding_dim != hidden_dim:
                self.emb_to_hidden = nn.Linear(embedding_dim, hidden_dim)
            else:
                self.emb_to_hidden = nn.Identity()
            self.pos_embed_1d = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)
            layer = nn.TransformerDecoderLayer(
                d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 2,
                dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
            self.transformer = nn.TransformerDecoder(layer, num_layers=num_decoder_layers)
            self.out_norm = nn.LayerNorm(hidden_dim)
            self.output = nn.Linear(hidden_dim, vocab_size)

    def _prob_to_grid(self, change_prob, size):
        """变化概率降采样到 token 网格。

        旧模型（无多尺度）沿用 bilinear 插值以保证已训练 checkpoint 行为不变；注意 bilinear 在
        32 倍降采样时只采样少量像素，极小变化可能被漏掉。多尺度模型改用自适应最大池化：
        只要网格内存在变化像素，该 token 就能获得引导。
        """
        p = change_prob.detach()
        if self.use_multiscale:
            return F.adaptive_max_pool2d(p, (size, size))
        return F.interpolate(p, size=(size, size), mode='bilinear', align_corners=False)

    def encode_visual(self, features, change_prob=None, semantic_probs=None, ms_features=None):
        # features: [B, C, H, W] -> tokens: [B, 64 (+G*G), hidden_dim]
        grid = self.grid_pool(features)
        tokens = self.vis_proj(grid.flatten(2).transpose(1, 2)) + self.pos_embed_2d
        if self.semantic_prob_inject and semantic_probs is not None:
            sem_8x8 = F.interpolate(semantic_probs.detach(), size=(8, 8), mode='bilinear', align_corners=False)
            tokens = tokens + self.sem_prob_proj(sem_8x8.flatten(2).transpose(1, 2))
        prob_tokens = self._prob_to_grid(change_prob, 8).flatten(1) if change_prob is not None else None

        if self.use_multiscale:
            if ms_features is None:
                raise ValueError('启用多尺度描述记忆时必须传入检测解码器特征 ms_features')
            g = self.ms_grid
            ms = self.ms_avg_pool(ms_features) + self.ms_max_pool(ms_features)
            ms_tokens = self.ms_proj(ms.flatten(2).transpose(1, 2)) + self.ms_pos_embed + self.ms_level_embed
            if self.semantic_prob_inject and semantic_probs is not None:
                sem_g = F.adaptive_avg_pool2d(semantic_probs.detach(), (g, g))
                ms_tokens = ms_tokens + self.sem_prob_proj(sem_g.flatten(2).transpose(1, 2))
            tokens = torch.cat([tokens, ms_tokens], dim=1)
            if prob_tokens is not None:
                prob_tokens = torch.cat([prob_tokens, self._prob_to_grid(change_prob, g).flatten(1)], dim=1)

        tokens = self.vis_drop(tokens)
        last_attn = None
        for block in self.attn_blocks:
            tokens, last_attn = block(tokens, prob_tokens)
        # 计算空间重要性图用于可视化：对多头和 query 维取平均，得到每个 token 的被关注度
        attn_map = None
        if last_attn is not None:
            weight = last_attn.mean(dim=(1, 2))  # [B, N]
            attn_map = weight[:, :64].reshape(-1, 1, 8, 8)
            if self.use_multiscale:
                g = self.ms_grid
                # 8x8 token 的注意力质量均分到其覆盖的 GxG 子格，再与多尺度 token 的注意力相加
                coarse = F.interpolate(attn_map, size=(g, g), mode='nearest') * (64.0 / (g * g))
                attn_map = coarse + weight[:, 64:].reshape(-1, 1, g, g)
        return tokens, prob_tokens, attn_map

    def _pool_for_gru(self, tokens, prob_tokens=None):
        scores = self.token_pool_score(tokens).squeeze(-1)  # [B, N]
        if self.mask_guided and prob_tokens is not None:
            scores = scores + prob_tokens.flatten(1)
        weights = scores.softmax(dim=-1).unsqueeze(-1)
        pooled = (tokens * weights).sum(dim=1)
        return torch.tanh(pooled).unsqueeze(0)

    def forward(self, features, input_tokens, change_prob=None, semantic_probs=None, ms_features=None):
        vis_tokens, prob_8x8, _ = self.encode_visual(features, change_prob, semantic_probs, ms_features)
        if self.decoder_type == 'gru':
            h0 = self._pool_for_gru(vis_tokens, prob_8x8)
            states, _ = self.gru(self.emb_drop(self.embedding(input_tokens)), h0)
            return self.output(states)

        seq_len = input_tokens.size(1)
        tgt = self.emb_to_hidden(self.embedding(input_tokens)) + self.pos_embed_1d[:, :seq_len]
        tgt = self.emb_drop(tgt)
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=input_tokens.device), diagonal=1)
        pad_mask = input_tokens.eq(0)
        decoded = self.transformer(tgt, vis_tokens, tgt_mask=causal_mask, tgt_key_padding_mask=pad_mask)
        return self.output(self.out_norm(decoded))

    @torch.no_grad()
    def greedy(self, features, start_id=1, end_id=2, max_length=40, change_prob=None, semantic_probs=None,
               ms_features=None):
        vis_tokens, prob_8x8, attn_map = self.encode_visual(features, change_prob, semantic_probs, ms_features)
        self._last_attn_map = attn_map
        batch_size = features.size(0)
        device = features.device
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        generated = []

        if self.decoder_type == 'gru':
            hidden = self._pool_for_gru(vis_tokens, prob_8x8)
            token = torch.full((batch_size, 1), start_id, dtype=torch.long, device=device)
            for _ in range(max_length):
                state, hidden = self.gru(self.embedding(token), hidden)
                logits = self.output(state[:, -1])
                logits[:, 0] = -torch.inf
                logits[:, start_id] = -torch.inf
                next_token = torch.where(finished, end_id, logits.argmax(-1))
                generated.append(next_token)
                finished |= next_token.eq(end_id)
                token = next_token.unsqueeze(1)
                if finished.all():
                    break
            return torch.stack(generated, dim=1)

        # Transformer Decoder 自回归生成
        prefix = torch.full((batch_size, 1), start_id, dtype=torch.long, device=device)
        for _ in range(max_length):
            seq_len = prefix.size(1)
            tgt = self.emb_to_hidden(self.embedding(prefix)) + self.pos_embed_1d[:, :seq_len]
            causal_mask = torch.triu(
                torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
            decoded = self.transformer(tgt, vis_tokens, tgt_mask=causal_mask)
            logits = self.output(self.out_norm(decoded[:, -1]))
            logits[:, 0] = -torch.inf
            logits[:, start_id] = -torch.inf
            next_token = torch.where(finished, end_id, logits.argmax(-1))
            generated.append(next_token)
            finished |= next_token.eq(end_id)
            prefix = torch.cat([prefix, next_token.unsqueeze(1)], dim=1)
            if finished.all():
                break
        return torch.stack(generated, dim=1)

    @torch.no_grad()
    def beam_search(self, features, start_id=1, end_id=2, max_length=40,
                    beam_size=3, length_penalty=0.6, change_prob=None, semantic_probs=None, ms_features=None):
        """批量束搜索解码（同时支持 GRU 和 Transformer Decoder），beam_size <= 1 时退化为 greedy。"""
        if beam_size <= 1:
            return self.greedy(features, start_id, end_id, max_length, change_prob, semantic_probs, ms_features)

        vis_tokens, prob_8x8, attn_map = self.encode_visual(features, change_prob, semantic_probs, ms_features)
        self._last_attn_map = attn_map
        batch_size = features.size(0)
        device = features.device
        vocab_size = self.output.out_features
        k = min(beam_size, max(1, vocab_size - 2))

        scores = torch.full((batch_size, k), -1e9, dtype=torch.float32, device=device)
        scores[:, 0] = 0.0
        finished = torch.zeros((batch_size, k), dtype=torch.bool, device=device)
        lengths = torch.zeros((batch_size, k), dtype=torch.float32, device=device)
        sequences = torch.full((batch_size, k, 1), start_id, dtype=torch.long, device=device)

        if self.decoder_type == 'gru':
            h0 = self._pool_for_gru(vis_tokens, prob_8x8)  # [1, B, D]
            hidden = h0.unsqueeze(2).expand(1, batch_size, k, self.hidden_dim).reshape(1, batch_size * k, self.hidden_dim).contiguous()
        else:
            vis_exp = vis_tokens.unsqueeze(1).expand(batch_size, k, vis_tokens.size(1), self.hidden_dim).reshape(
                batch_size * k, vis_tokens.size(1), self.hidden_dim)

        for _ in range(max_length):
            if self.decoder_type == 'gru':
                last_tokens = sequences[:, :, -1].reshape(batch_size * k, 1)
                state, hidden = self.gru(self.embedding(last_tokens), hidden)
                logits = self.output(state[:, -1]).reshape(batch_size, k, vocab_size)
            else:
                seq_len = sequences.size(-1)
                prefix = sequences.reshape(batch_size * k, seq_len)
                tgt = self.emb_to_hidden(self.embedding(prefix)) + self.pos_embed_1d[:, :seq_len]
                causal_mask = torch.triu(
                    torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
                decoded = self.transformer(tgt, vis_exp, tgt_mask=causal_mask)
                logits = self.output(self.out_norm(decoded[:, -1])).reshape(batch_size, k, vocab_size)

            logits[:, :, 0] = -torch.inf
            logits[:, :, start_id] = -torch.inf
            log_probs = F.log_softmax(logits, dim=-1)

            if finished.any():
                finished_lp = torch.full_like(log_probs, -1e9)
                finished_lp[:, :, end_id] = 0.0
                log_probs = torch.where(finished.unsqueeze(-1), finished_lp, log_probs)

            cand_scores = scores.unsqueeze(-1) + log_probs  # [B, K, V]
            top_scores, top_indices = cand_scores.reshape(batch_size, k * vocab_size).topk(k, dim=-1)
            beam_idx = top_indices // vocab_size
            token_idx = top_indices % vocab_size

            parent_seqs = sequences.gather(1, beam_idx.unsqueeze(-1).expand(-1, -1, sequences.size(-1)))
            sequences = torch.cat([parent_seqs, token_idx.unsqueeze(-1)], dim=-1)

            parent_finished = finished.gather(1, beam_idx)
            parent_lengths = lengths.gather(1, beam_idx)
            lengths = parent_lengths + (~parent_finished).float()
            finished = parent_finished | token_idx.eq(end_id)
            scores = top_scores

            if self.decoder_type == 'gru':
                hidden = hidden.reshape(1, batch_size, k, self.hidden_dim).gather(
                    2, beam_idx.unsqueeze(0).unsqueeze(-1).expand(1, -1, -1, self.hidden_dim)
                ).reshape(1, batch_size * k, self.hidden_dim).contiguous()

            if finished.all():
                break

        norm_scores = scores / (lengths.clamp(min=1.0) ** length_penalty)
        best_beam = norm_scores.argmax(dim=-1)
        return sequences[torch.arange(batch_size, device=device), best_beam, 1:]
