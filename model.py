import math
import torch
import torch.nn as nn
from torch.distributions import Categorical


def layer_init(layer: nn.Linear, std: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class CardTransformer(nn.Module):
    def __init__(
        self,
        obs_size: int = 165,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
    ):
        super().__init__()
        self.state_proj = nn.Sequential(
            layer_init(nn.Linear(obs_size, d_model)),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            layer_init(nn.Linear(d_model, d_model)),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        self.suit_emb = nn.Embedding(4, d_model)
        self.rank_emb = nn.Embedding(12, d_model)
        self.seat_emb = nn.Embedding(6, d_model)
        self.trick_emb = nn.Embedding(8, d_model)
        self.pos_emb = nn.Embedding(6, d_model)
        self.trump_emb = nn.Embedding(2, d_model)
        self.won_emb = nn.Embedding(3, d_model)

        for emb in (
            self.suit_emb,
            self.rank_emb,
            self.seat_emb,
            self.trick_emb,
            self.pos_emb,
            self.trump_emb,
            self.won_emb,
        ):
            nn.init.normal_(emb.weight, std=0.2)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.bid_head = nn.Sequential(
            layer_init(nn.Linear(d_model, d_model)),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            layer_init(nn.Linear(d_model, 9), std=0.01),
        )
        self.play_head = layer_init(nn.Linear(d_model, 48), std=0.01)
        self.value_head = layer_init(nn.Linear(d_model, 1), std=1.0)

        slots = torch.arange(48, dtype=torch.long)
        self.register_buffer("trick_idx", slots // 6, persistent=False)
        self.register_buffer("pos_idx", slots % 6, persistent=False)

    def _encode_play(
        self,
        h_play: torch.Tensor,
        static_obs: torch.Tensor,
        trick_cards: torch.Tensor,
        trick_seats: torch.Tensor,
        trick_winners: torch.Tensor,
    ) -> torch.Tensor:
        p = h_play.shape[0]
        tc = trick_cards.reshape(p, 48)
        valid = tc != -1
        max_len = int(valid.sum(dim=1).max().item())
        if max_len == 0:
            return h_play

        tc_s = tc[:, :max_len].clamp(min=0).long()
        ts_s = trick_seats.reshape(p, 48)[:, :max_len].clamp(min=0).long()
        tw_s = (
            trick_winners.unsqueeze(-1)
            .expand(-1, 8, 6)
            .reshape(p, 48)[:, :max_len]
            .long()
        )

        trump = static_obs[:, 48:53].argmax(dim=-1) - 1
        suit = tc_s // 12
        rank = tc_s % 12
        is_trump = (suit == trump.unsqueeze(1)).long()
        won_status = (tw_s != -1).long() * (1 + (tw_s == ts_s).long())

        card_tokens = (
            self.suit_emb(suit)
            + self.rank_emb(rank)
            + self.seat_emb(ts_s)
            + self.trick_emb(self.trick_idx[:max_len])
            + self.pos_emb(self.pos_idx[:max_len])
            + self.trump_emb(is_trump)
            + self.won_emb(won_status)
        )

        seq = torch.cat([h_play.unsqueeze(1), card_tokens], dim=1)
        pad_mask = torch.zeros((p, 1 + max_len), dtype=torch.bool, device=h_play.device)
        pad_mask[:, 1:] = ~valid[:, :max_len]
        return self.transformer(seq, src_key_padding_mask=pad_mask)[:, 0]

    def get_action_and_value(
        self,
        static_obs: torch.Tensor,
        trick_cards: torch.Tensor,
        trick_seats: torch.Tensor,
        trick_winners: torch.Tensor,
        mask: torch.Tensor,
        phase: torch.Tensor,
        action: torch.Tensor | None = None,
    ):
        n = static_obs.shape[0]
        device = static_obs.device
        out_act = torch.empty(n, dtype=torch.long, device=device) if action is None else action
        log_probs = torch.empty(n, dtype=torch.float32, device=device)
        entropies = torch.empty(n, dtype=torch.float32, device=device)
        values = torch.empty(n, dtype=torch.float32, device=device)

        state = self.state_proj(static_obs)

        bid_idx = (~phase).nonzero(as_tuple=True)[0]
        if bid_idx.numel() > 0:
            h_bid = state[bid_idx]
            logits = self.bid_head(h_bid).masked_fill(~mask[bid_idx, :9], -1e9)
            dist = Categorical(logits=logits)
            a = dist.sample() if action is None else action[bid_idx]
            if action is None:
                out_act[bid_idx] = a
            log_probs[bid_idx] = dist.log_prob(a)
            entropies[bid_idx] = dist.entropy()
            values[bid_idx] = self.value_head(h_bid).squeeze(-1)

        play_idx = phase.nonzero(as_tuple=True)[0]
        if play_idx.numel() > 0:
            h_play = self._encode_play(
                state[play_idx],
                static_obs[play_idx],
                trick_cards[play_idx],
                trick_seats[play_idx],
                trick_winners[play_idx],
            )
            logits = self.play_head(h_play).masked_fill(~mask[play_idx], -1e9)
            dist = Categorical(logits=logits)
            a = dist.sample() if action is None else action[play_idx]
            if action is None:
                out_act[play_idx] = a
            log_probs[play_idx] = dist.log_prob(a)
            entropies[play_idx] = dist.entropy()
            values[play_idx] = self.value_head(h_play).squeeze(-1)

        return out_act, log_probs, entropies, values