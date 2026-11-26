import torch
from torch import nn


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
