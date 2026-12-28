import csv
import os
import time
import numpy as np
import torch
import torch.nn as nn

from card_env import VecEnv
from eval import eval_duplicate, heuristic_policy, make_model_policy
from model import CardTransformer

# Run config (~3 hours at ~7-9s/iter for 1400 iters from iter 100 -> 1500)
SEED = 42
RESUME_FROM = "ckpts_v2/ckpt_iter250.pt"  # or "ckpts/ckpt_iter1300.pt"
SEED_POOL_CKPTS = (
    "ckpts/ckpt_iter750.pt",
    "ckpts/ckpt_iter1000.pt",
    "ckpts/ckpt_iter1300.pt",
    "ckpts_v2/ckpt_iter150.pt",
    "ckpts_v2/ckpt_iter250.pt",
)
CKPT_DIR = "ckpts_v4"
LOG_PATH = "train_log_v4.csv"

TOTAL_ITERS = 1000
LR_START = 5e-5
LR_END = 1e-5
# Delete the second `LR_START = 1e-4` line below.

# Keep the h6-h8 skew that produced v2_250's gains over v1_1300
# (or revert to [1, 1, 1, 1, 1, 1, 1, 2] for the original v1 mix).
HS_WEIGHTS = np.array([1, 1, 1, 1, 1, 2, 3, 4], dtype=np.float64)


def slice_obs_state_dict(
    sd: dict[str, torch.Tensor], target_obs: int
) -> tuple[dict[str, torch.Tensor], bool]:
    w = sd["state_proj.0.weight"]
    if w.shape[1] == target_obs:
        return sd, False
    if w.shape[1] < target_obs:
        raise ValueError(f"Checkpoint obs_size {w.shape[1]} < {target_obs}")
    out = dict(sd)
    out["state_proj.0.weight"] = w[:, :target_obs].contiguous().clone()
    return out, True

NUM_ENVS = 1024
TARGET_STEPS = 32768
MINIBATCH_SIZE = 2048
UPDATE_EPOCHS = 3
SAVE_EVERY = 50
POOL_EVERY = 25
EVAL_EVERY = 50

TARGET_KL = 0.025
GAMMA = 1.0
GAE_LAMBDA = 0.95
CLIP_COEF = 0.2
VF_COEF = 0.5
ENT_COEF = 0.01
MAX_GRAD_NORM = 0.5
REWARD_SCALE = 10.0

# Oversample h=8 (no-trump) bids slightly; eval stays uniform
HS_WEIGHTS = np.array([1, 1, 1, 1, 1, 2, 3, 4], dtype=np.float64)
HS_PROBS = HS_WEIGHTS / HS_WEIGHTS.sum()


def sample_hand_sizes(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.choice(np.arange(1, 9, dtype=np.int32), size=n, p=HS_PROBS)


def sample_env_seats(rng: np.random.Generator, has_pool: bool) -> np.ndarray:
    row = np.ones(6, dtype=bool)
    if not has_pool:
        return row
    u = rng.random()
    if u < 0.50:
        return row
    if u < 0.75:
        row[:] = False
        row[int(rng.integers(6))] = True
        return row
    row[int(rng.integers(6))] = False
    return row


def snapshot_cpu(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def compute_gae(values: list[float], final_reward: float, gamma: float, lam: float):
    n = len(values)
    adv = [0.0] * n
    ret = [0.0] * n
    gae = 0.0
    for t in range(n - 1, -1, -1):
        next_val = 0.0 if t == n - 1 else values[t + 1]
        r = final_reward if t == n - 1 else 0.0
        delta = r + gamma * next_val - values[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
        ret[t] = gae + values[t]
    return adv, ret


def new_batch():
    return {
        "obs": [], "tc": [], "ts": [], "tw": [],
        "mask": [], "phase": [], "act": [],
        "logp": [], "val": [], "adv": [], "ret": [],
    }


def run_quick_eval(model: CardTransformer, device: torch.device):
    model.eval()
    cand = make_model_policy(model, device, greedy=True)
    _, m_1v5, hs_1v5 = eval_duplicate(
        cand, heuristic_policy, num_deals=64, num_rounds=6, seed=12345
    )
    _, m_5v1, hs_5v1 = eval_duplicate(
        heuristic_policy, cand, num_deals=64, num_rounds=6, seed=12345
    )
    model.train()
    h8_1 = float(m_1v5[hs_1v5 == 8].mean()) if (hs_1v5 == 8).any() else float("nan")
    h8_5 = float(m_5v1[hs_5v1 == 8].mean()) if (hs_5v1 == 8).any() else float("nan")
    return float(m_1v5.mean()), float(m_5v1.mean()), h8_1, h8_5


def save_ckpt(path: str, model: CardTransformer, optimizer: torch.optim.Optimizer, it: int):
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "iter": it},
        path,
    )


def main():
    assert torch.cuda.is_available(), (
        f"CUDA unavailable (torch {torch.__version__}, cuda={torch.version.cuda})"
    )
    device = torch.device("cuda")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)})", flush=True)

    os.makedirs(CKPT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    env = VecEnv(NUM_ENVS, seed=SEED)
    model = CardTransformer(obs_size=VecEnv.OBS_SIZE).to(device)
    opp_model = CardTransformer(obs_size=VecEnv.OBS_SIZE).to(device)
    opp_model.eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_START, eps=1e-5)

    start_iter = 0
    pool: list[dict[str, torch.Tensor]] = []

    if RESUME_FROM is not None:
        ckpt = torch.load(RESUME_FROM, map_location=device, weights_only=True)
        sd, sliced = slice_obs_state_dict(ckpt["model"], VecEnv.OBS_SIZE)
        model.load_state_dict(sd)
        if sliced:
            start_iter = 0
            print(f"Resumed {RESUME_FROM} (obs -> {VecEnv.OBS_SIZE}, fresh optimizer)", flush=True)
        else:
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            start_iter = int(ckpt.get("iter", 0))
            print(f"Resumed {RESUME_FROM} at iter {start_iter}", flush=True)

    for p in SEED_POOL_CKPTS:
        if os.path.exists(p):
            c = torch.load(p, map_location="cpu", weights_only=True)
            sd, _ = slice_obs_state_dict(c["model"], VecEnv.OBS_SIZE)
            pool.append(snapshot_cpu(sd))
    print(f"Initial opponent pool size: {len(pool)}", flush=True)

    need_header = not os.path.exists(LOG_PATH) or os.path.getsize(LOG_PATH) == 0
    log_f = open(LOG_PATH, "a", newline="")
    writer = csv.writer(log_f)
    if need_header:
        writer.writerow([
            "iter", "steps", "score", "hit", "ev", "kl", "ent", "vl", "lr", "dt",
            "eval_1v5", "eval_5v1", "eval_h8_1v5", "eval_h8_5v1",
        ])
        log_f.flush()

    obs = np.empty((NUM_ENVS, VecEnv.OBS_SIZE), dtype=np.float32)
    mask = np.empty((NUM_ENVS, 48), dtype=bool)
    phase = np.empty(NUM_ENVS, dtype=bool)
    players = np.empty(NUM_ENVS, dtype=np.int32)
    tc = np.empty((NUM_ENVS, 8, 6), dtype=np.int8)
    ts = np.empty((NUM_ENVS, 8, 6), dtype=np.int8)
    tw = np.empty((NUM_ENVS, 8), dtype=np.int8)
    dones = np.empty(NUM_ENVS, dtype=bool)
    rewards = np.empty((NUM_ENVS, 6), dtype=np.float32)
    env_arange = np.arange(NUM_ENVS)

    hand_sizes = sample_hand_sizes(rng, NUM_ENVS)
    env.reset(hand_sizes, obs, mask, phase, players, tc, ts, tw)

    seat_is_learner = np.stack(
        [sample_env_seats(rng, len(pool) > 0) for _ in range(NUM_ENVS)]
    )
    pending = [[[] for _ in range(6)] for _ in range(NUM_ENVS)]

    # Baseline eval at startup so iter start_iter is logged and eval path is verified
    e1, e5, eh1, eh5 = run_quick_eval(model, device)
    print(
        f"eval iter {start_iter:4d} | 1v5 {e1:+.2f} (h8 {eh1:+.2f}) "
        f"| 5v1 {e5:+.2f} (h8 {eh5:+.2f})",
        flush=True,
    )

    last_it = start_iter
    try:
        for it in range(start_iter + 1, TOTAL_ITERS + 1):
            last_it = it
            t0 = time.perf_counter()

            progress = (it - start_iter - 1) / max(1, TOTAL_ITERS - start_iter - 1)
            lr = LR_END + (LR_START - LR_END) * (1.0 - progress)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Pick one historical snapshot per iteration for fast GPU batching
            if pool:
                if rng.random() < 0.5:
                    sd = pool[int(rng.integers(len(pool) // 2, len(pool)))]
                else:
                    sd = pool[int(rng.integers(len(pool)))]
                opp_model.load_state_dict(sd, strict=True)
                opp_model.eval()

            batch = new_batch()
            round_scores = []

            # 1. Rollout
            while len(batch["obs"]) < TARGET_STEPS:
                active_learn = seat_is_learner[env_arange, players]
                act_np = np.empty(NUM_ENVS, dtype=np.int32)
                logp_np = np.empty(NUM_ENVS, dtype=np.float32)
                val_np = np.empty(NUM_ENVS, dtype=np.float32)

                learn_idx = np.flatnonzero(active_learn)
                if learn_idx.size > 0:
                    with torch.no_grad():
                        a_t, lp_t, _, v_t = model.get_action_and_value(
                            torch.from_numpy(obs[learn_idx]).to(device),
                            torch.from_numpy(tc[learn_idx]).to(device),
                            torch.from_numpy(ts[learn_idx]).to(device),
                            torch.from_numpy(tw[learn_idx]).to(device),
                            torch.from_numpy(mask[learn_idx]).to(device),
                            torch.from_numpy(phase[learn_idx]).to(device),
                        )
                    act_np[learn_idx] = a_t.cpu().numpy().astype(np.int32)
                    logp_np[learn_idx] = lp_t.cpu().numpy()
                    val_np[learn_idx] = v_t.cpu().numpy()

                opp_idx = np.flatnonzero(~active_learn)
                if opp_idx.size > 0:
                    with torch.no_grad():
                        a_t, _, _, _ = opp_model.get_action_and_value(
                            torch.from_numpy(obs[opp_idx]).to(device),
                            torch.from_numpy(tc[opp_idx]).to(device),
                            torch.from_numpy(ts[opp_idx]).to(device),
                            torch.from_numpy(tw[opp_idx]).to(device),
                            torch.from_numpy(mask[opp_idx]).to(device),
                            torch.from_numpy(phase[opp_idx]).to(device),
                        )
                    act_np[opp_idx] = a_t.cpu().numpy().astype(np.int32)

                for e in learn_idx:
                    s = int(players[e])
                    pending[e][s].append((
                        obs[e].copy(),
                        tc[e].copy(),
                        ts[e].copy(),
                        tw[e].copy(),
                        mask[e].copy(),
                        bool(phase[e]),
                        int(act_np[e]),
                        float(logp_np[e]),
                        float(val_np[e]),
                    ))

                next_hs = sample_hand_sizes(rng, NUM_ENVS)
                env.step(act_np, next_hs, obs, mask, phase, players, tc, ts, tw, dones, rewards)

                # 2. Flush completed rounds
                for e in np.flatnonzero(dones):
                    for s in range(6):
                        if not seat_is_learner[e, s]:
                            continue
                        traj = pending[e][s]
                        assert len(traj) >= 2
                        raw_r = float(rewards[e, s])
                        round_scores.append(raw_r)
                        vals = [step[8] for step in traj]
                        adv, ret = compute_gae(vals, raw_r / REWARD_SCALE, GAMMA, GAE_LAMBDA)

                        for step, a_i, r_i in zip(traj, adv, ret):
                            batch["obs"].append(step[0])
                            batch["tc"].append(step[1])
                            batch["ts"].append(step[2])
                            batch["tw"].append(step[3])
                            batch["mask"].append(step[4])
                            batch["phase"].append(step[5])
                            batch["act"].append(step[6])
                            batch["logp"].append(step[7])
                            batch["val"].append(step[8])
                            batch["adv"].append(a_i)
                            batch["ret"].append(r_i)

                        traj.clear()
                    seat_is_learner[e] = sample_env_seats(rng, len(pool) > 0)

            b_obs = torch.as_tensor(np.stack(batch["obs"]), dtype=torch.float32, device=device)
            b_tc = torch.as_tensor(np.stack(batch["tc"]), dtype=torch.int8, device=device)
            b_ts = torch.as_tensor(np.stack(batch["ts"]), dtype=torch.int8, device=device)
            b_tw = torch.as_tensor(np.stack(batch["tw"]), dtype=torch.int8, device=device)
            b_mask = torch.as_tensor(np.stack(batch["mask"]), dtype=torch.bool, device=device)
            b_phase = torch.tensor(batch["phase"], dtype=torch.bool, device=device)
            b_act = torch.tensor(batch["act"], dtype=torch.long, device=device)
            b_logp = torch.tensor(batch["logp"], dtype=torch.float32, device=device)
            b_val = torch.tensor(batch["val"], dtype=torch.float32, device=device)
            b_adv = torch.tensor(batch["adv"], dtype=torch.float32, device=device)
            b_ret = torch.tensor(batch["ret"], dtype=torch.float32, device=device)

            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            with torch.no_grad():
                explained_var = (
                    1.0 - torch.var(b_ret - b_val) / (torch.var(b_ret) + 1e-8)
                ).item()

            # 3. PPO Update with KL safety stop
            m = b_obs.shape[0]
            vl_sum = ent_sum = kl_sum = 0.0
            n_updates = 0
            stop_early = False

            for _ in range(UPDATE_EPOCHS):
                perm = torch.randperm(m, device=device)
                ep_kl_sum = 0.0
                ep_n = 0
                for start in range(0, m, MINIBATCH_SIZE):
                    mb = perm[start : start + MINIBATCH_SIZE]
                    if mb.numel() < 128:
                        continue
                    _, new_logp, entropy, new_val = model.get_action_and_value(
                        b_obs[mb], b_tc[mb], b_ts[mb], b_tw[mb],
                        b_mask[mb], b_phase[mb], b_act[mb],
                    )
                    log_ratio = new_logp - b_logp[mb]
                    ratio = log_ratio.exp()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()

                    mb_adv = b_adv[mb]
                    pg_loss = torch.max(
                        -mb_adv * ratio,
                        -mb_adv * torch.clamp(ratio, 1.0 - CLIP_COEF, 1.0 + CLIP_COEF),
                    ).mean()
                    v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    ent_loss = entropy.mean()

                    loss = pg_loss - ENT_COEF * ent_loss + VF_COEF * v_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                    optimizer.step()

                    kl_v = approx_kl.item()
                    vl_sum += v_loss.item()
                    ent_sum += ent_loss.item()
                    kl_sum += kl_v
                    ep_kl_sum += kl_v
                    ep_n += 1
                    n_updates += 1

                    if kl_v > TARGET_KL * 2.0:
                        stop_early = True
                        break
                if stop_early or (ep_n > 0 and ep_kl_sum / ep_n > TARGET_KL):
                    break

            if it % POOL_EVERY == 0:
                pool.append(snapshot_cpu(model.state_dict()))

            if it % SAVE_EVERY == 0:
                save_ckpt(os.path.join(CKPT_DIR, f"ckpt_iter{it}.pt"), model, optimizer, it)

            scores_np = np.asarray(round_scores, dtype=np.float32)
            score_mean = float(scores_np.mean())
            hit_rate = float((scores_np >= 5.0).mean()) * 100.0
            kl_mean = kl_sum / n_updates
            ent_mean = ent_sum / n_updates
            vl_mean = vl_sum / n_updates
            dt = time.perf_counter() - t0

            row_eval = ["", "", "", ""]
            if it % EVAL_EVERY == 0:
                e1, e5, eh1, eh5 = run_quick_eval(model, device)
                row_eval = [f"{e1:.4f}", f"{e5:.4f}", f"{eh1:.4f}", f"{eh5:.4f}"]
                print(
                    f"eval iter {it:4d} | 1v5 {e1:+.2f} (h8 {eh1:+.2f}) "
                    f"| 5v1 {e5:+.2f} (h8 {eh5:+.2f}) | pool {len(pool)}",
                    flush=True,
                )

            print(
                f"iter {it:4d} | steps {m:5d} | score {score_mean:+6.2f} "
                f"| hit {hit_rate:5.1f}% | ev {explained_var:+.2f} "
                f"| kl {kl_mean:.4f} | ent {ent_mean:.2f} | vl {vl_mean:.3f} "
                f"| lr {lr:.1e} | {dt:.2f}s",
                flush=True,
            )

            writer.writerow([
                it, m, f"{score_mean:.4f}", f"{hit_rate:.2f}",
                f"{explained_var:.4f}", f"{kl_mean:.5f}", f"{ent_mean:.4f}",
                f"{vl_mean:.5f}", f"{lr:.2e}", f"{dt:.2f}", *row_eval,
            ])
            log_f.flush()
    except KeyboardInterrupt:
        out = os.path.join(CKPT_DIR, f"ckpt_interrupted_iter{last_it}.pt")
        save_ckpt(out, model, optimizer, last_it)
        print(f"Interrupted — saved {out}", flush=True)
    finally:
        log_f.close()


if __name__ == "__main__":
    main()