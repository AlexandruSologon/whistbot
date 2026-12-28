import numpy as np
from card_env import VecEnv

N = 64
env = VecEnv(N, seed=42)
rng = np.random.default_rng(42)

obs = np.empty((N, VecEnv.OBS_SIZE), dtype=np.float32)
mask = np.empty((N, 48), dtype=bool)
phase = np.empty(N, dtype=bool)
players = np.empty(N, dtype=np.int32)
trick_cards = np.empty((N, 8, 6), dtype=np.int8)
trick_seats = np.empty((N, 8, 6), dtype=np.int8)
trick_winners = np.empty((N, 8), dtype=np.int8)
dones = np.empty(N, dtype=bool)
rewards = np.empty((N, 6), dtype=np.float32)
actions = np.empty(N, dtype=np.int32)

hand_sizes = rng.integers(1, 9, size=N, dtype=np.int32)
env.reset(hand_sizes, obs, mask, phase, players, trick_cards, trick_seats, trick_winners)

completed = 0
for _ in range(200):
    assert np.all(np.isfinite(obs))
    assert np.all(mask.any(axis=1))
    for i in range(N):
        valid = np.flatnonzero(mask[i])
        actions[i] = int(rng.choice(valid))
    next_hs = rng.integers(1, 9, size=N, dtype=np.int32)
    env.step(
        actions, next_hs, obs, mask, phase, players,
        trick_cards, trick_seats, trick_winners, dones, rewards,
    )
    if dones.any():
        r = rewards[dones]
        assert np.all(r >= -8.0) and np.all(r <= 13.0)
        completed += int(dones.sum())

print(f"OK | completed rounds: {completed}")