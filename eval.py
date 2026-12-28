import numpy as np
import torch

from card_env import VecEnv
from model import CardTransformer


def load_model(ckpt_path: str, device: torch.device) -> CardTransformer:
    model = CardTransformer(obs_size=VecEnv.OBS_SIZE).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def make_model_policy(model: CardTransformer, device: torch.device, greedy: bool = True):
    @torch.no_grad()
    def policy(obs, tc, ts, tw, mask, phase):
        obs_t = torch.from_numpy(obs).to(device)
        tc_t = torch.from_numpy(tc).to(device)
        ts_t = torch.from_numpy(ts).to(device)
        tw_t = torch.from_numpy(tw).to(device)
        mask_t = torch.from_numpy(mask).to(device)
        phase_t = torch.from_numpy(phase).to(device)

        if not greedy:
            act, _, _, _ = model.get_action_and_value(obs_t, tc_t, ts_t, tw_t, mask_t, phase_t)
            return act.cpu().numpy().astype(np.int32)

        n = obs_t.shape[0]
        out = torch.empty(n, dtype=torch.long, device=device)
        state = model.state_proj(obs_t)

        bid_idx = (~phase_t).nonzero(as_tuple=True)[0]
        if bid_idx.numel() > 0:
            logits = model.bid_head(state[bid_idx]).masked_fill(~mask_t[bid_idx, :9], -1e9)
            out[bid_idx] = logits.argmax(dim=-1)

        play_idx = phase_t.nonzero(as_tuple=True)[0]
        if play_idx.numel() > 0:
            h_play = model._encode_play(
                state[play_idx], obs_t[play_idx], tc_t[play_idx], ts_t[play_idx], tw_t[play_idx]
            )
            logits = model.play_head(h_play).masked_fill(~mask_t[play_idx], -1e9)
            out[play_idx] = logits.argmax(dim=-1)

        return out.cpu().numpy().astype(np.int32)

    return policy


def make_random_policy(seed: int = 0):
    rng = np.random.default_rng(seed)

    def policy(obs, tc, ts, tw, mask, phase):
        out = np.empty(mask.shape[0], dtype=np.int32)
        for i in range(mask.shape[0]):
            out[i] = int(rng.choice(np.flatnonzero(mask[i])))
        return out

    return policy


def heuristic_policy(obs, tc, ts, tw, mask, phase):
    """Simple held-out baseline: bids expected winners, conserves trumps/high cards."""
    n = obs.shape[0]
    out = np.empty(n, dtype=np.int32)

    for i in range(n):
        legal = np.flatnonzero(mask[i])
        trump = int(np.argmax(obs[i, 48:53])) - 1

        if not phase[i]:
            hand = np.flatnonzero(obs[i, :48] > 0.5)
            est = 0.0
            for c in hand:
                s, r = c // 12, c % 12
                if s == trump:
                    est += 0.9 if r >= 9 else (0.55 if r >= 6 else 0.25)
                else:
                    est += 0.85 if r == 11 else (0.45 if r == 10 else (0.15 if r == 9 else 0.0))
            target = round(est)
            out[i] = int(legal[np.argmin(np.abs(legal - target))])
            continue

        my_bid = round(obs[i, 113] * 8.0)
        my_won = round(obs[i, 114] * 8.0)
        need = my_bid - my_won

        wc_slice = obs[i, 58:106]
        win_c = int(np.argmax(wc_slice)) if wc_slice.sum() > 0.5 else -1

        def strength(c):
            return (1 if c // 12 == trump else 0, c % 12)

        def beats(c):
            cs, cr = c // 12, c % 12
            ws, wr = win_c // 12, win_c % 12
            return (cr > wr) if cs == ws else (cs == trump)

        if win_c == -1:
            out[i] = int(max(legal, key=strength) if need > 0 else min(legal, key=strength))
        else:
            winners = [c for c in legal if beats(c)]
            losers = [c for c in legal if not beats(c)]
            if need > 0:
                out[i] = int(min(winners, key=strength) if winners else min(legal, key=strength))
            else:
                out[i] = int(max(losers, key=strength) if losers else max(winners, key=strength))

    return out


def eval_duplicate(solo_fn, table_fn, num_deals: int = 256, num_rounds: int = 12, seed: int = 12345):
    """Runs identical deals across all 6 seat rotations: solo_fn in 1 seat vs 5 table_fn."""
    rng = np.random.default_rng(seed)
    envs = [VecEnv(num_deals, seed=seed) for _ in range(6)]
    bufs = [
        (
            np.empty((num_deals, VecEnv.OBS_SIZE), dtype=np.float32),
            np.empty((num_deals, 48), dtype=bool),
            np.empty(num_deals, dtype=bool),
            np.empty(num_deals, dtype=np.int32),
            np.empty((num_deals, 8, 6), dtype=np.int8),
            np.empty((num_deals, 8, 6), dtype=np.int8),
            np.empty((num_deals, 8), dtype=np.int8),
            np.empty(num_deals, dtype=bool),
            np.empty((num_deals, 6), dtype=np.float32),
        )
        for _ in range(6)
    ]

    init_hs = rng.integers(1, 9, size=num_deals, dtype=np.int32)
    current_hs = init_hs.copy()
    for r in range(6):
        obs, mask, phase, players, tc, ts, tw, _, _ = bufs[r]
        envs[r].reset(init_hs, obs, mask, phase, players, tc, ts, tw)

    target_rounds = num_deals * num_rounds
    raw_all, margin_all, hs_all = [], [], []
    done_count = 0

    while done_count < target_rounds:
        next_hs = rng.integers(1, 9, size=num_deals, dtype=np.int32)
        for r in range(6):
            obs, mask, phase, players, tc, ts, tw, dones, rewards = bufs[r]
            actions = np.empty(num_deals, dtype=np.int32)

            solo_idx = players == r
            if solo_idx.any():
                actions[solo_idx] = solo_fn(
                    obs[solo_idx], tc[solo_idx], ts[solo_idx], tw[solo_idx],
                    mask[solo_idx], phase[solo_idx],
                )
            opp_idx = ~solo_idx
            if opp_idx.any():
                actions[opp_idx] = table_fn(
                    obs[opp_idx], tc[opp_idx], ts[opp_idx], tw[opp_idx],
                    mask[opp_idx], phase[opp_idx],
                )
            envs[r].step(actions, next_hs, obs, mask, phase, players, tc, ts, tw, dones, rewards)

        dones_0 = bufs[0][7]
        if dones_0.any():
            for r in range(1, 6):
                assert np.array_equal(bufs[r][7], dones_0), "Duplicate env desync"
            hs_done = current_hs[dones_0]
            for r in range(6):
                rew = bufs[r][8][dones_0]
                solo_r = rew[:, r]
                others_mean = (rew.sum(axis=1) - solo_r) / 5.0
                raw_all.append(solo_r)
                margin_all.append(solo_r - others_mean)
                hs_all.append(hs_done)
            done_count += int(dones_0.sum())
            current_hs[dones_0] = next_hs[dones_0]

    raw = np.concatenate(raw_all)
    margin = np.concatenate(margin_all)
    hs = np.concatenate(hs_all)
    return raw, margin, hs


def report(name: str, raw: np.ndarray, margin: np.ndarray, hs: np.ndarray):
    hit = (raw >= 5.0).mean() * 100.0
    print(f"{name:28s} | score {raw.mean():+6.2f} | margin {margin.mean():+6.2f} | hit {hit:5.1f}%")
    per_hs = " ".join(f"h{h}:{margin[hs == h].mean():+.2f}" for h in range(1, 9) if (hs == h).any())
    print(f"  margin by handsize: {per_hs}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cand = make_model_policy(load_model("ckpt_iter100.pt", device), device, greedy=True)
    old = make_model_policy(load_model("ckpt_iter50.pt", device), device, greedy=True)
    rand = make_random_policy(seed=99)

    for label, solo, table in [
        ("1v5 cand vs random", cand, rand),
        ("1v5 cand vs heuristic", cand, heuristic_policy),
        ("5v1 heuristic vs cand", heuristic_policy, cand),
        ("1v5 cand vs ckpt50", cand, old),
        ("5v1 ckpt50 vs cand", old, cand),
    ]:
        raw, margin, hs = eval_duplicate(solo, table, num_deals=128, num_rounds=8, seed=12345)
        report(label, raw, margin, hs)


if __name__ == "__main__":
    main()