import argparse
import os
import sys
import numpy as np
import torch

from card_env import VecEnv
from eval import heuristic_policy, make_model_policy
from model import CardTransformer

# Match these to your C++ suit/rank encoding if needed.
SUIT_KEYS = ("C", "D", "H", "S")
SUIT_SYMS = ("♣", "♦", "♥", "♠")
SUIT_NAMES = ("Clubs", "Diamonds", "Hearts", "Spades")
# 4-color deck tuned for dark terminals (swap to 97,91,91,97 for classic white/red).
SUIT_COLORS = ("\033[92m", "\033[96m", "\033[91m", "\033[97m")
RESET = "\033[0m"
RANK_NAMES = ("3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")
MATCH_SCHEDULE = [1] * 6 + [2, 3, 4, 5, 6, 7] + [8] * 6 + [7, 6, 5, 4, 3, 2] + [1] * 6

USE_COLOR = True
USE_UNICODE = True


def init_display(no_color: bool, ascii_only: bool):
    global USE_COLOR, USE_UNICODE
    USE_UNICODE = not ascii_only
    USE_COLOR = (not no_color) and sys.stdout.isatty()
    if USE_COLOR and os.name == "nt":
        os.system("")  # Enables ANSI escape codes in Windows cmd/PowerShell.


def suit_sym(s: int) -> str:
    return SUIT_SYMS[s] if USE_UNICODE else SUIT_KEYS[s]


def paint(text: str, s: int) -> str:
    return f"{SUIT_COLORS[s]}{text}{RESET}" if USE_COLOR else text


def fmt_card(c: int) -> str:
    s, r = c // 12, c % 12
    return paint(f"{RANK_NAMES[r]}{suit_sym(s)}", s)


def fmt_trump(trump: int) -> str:
    if trump < 0:
        return "NO TRUMP"
    return paint(f"{suit_sym(trump)} {SUIT_NAMES[trump]}", trump)


def sort_cards(cards, trump: int) -> list[int]:
    return sorted(
        (int(c) for c in cards),
        key=lambda c: (0 if c // 12 == trump else 1, c // 12, -(c % 12)),
    )


def fmt_hand(cards, trump: int) -> str:
    suits = ([trump] if trump >= 0 else []) + [s for s in range(4) if s != trump]
    parts = []
    for s in suits:
        cs = sorted((int(c) for c in cards if c // 12 == s), reverse=True)
        if cs:
            sym = suit_sym(s)
            tag = f"{sym}*" if s == trump else sym
            ranks = " ".join(RANK_NAMES[c % 12] for c in cs)
            parts.append(paint(f"{tag}: {ranks}", s))
    return " | ".join(parts)


def seat_label(s: int, human: int) -> str:
    return f"S{s}(YOU)" if s == human else f"S{s}"


def trick_winner(trick: list[tuple[int, int]], trump: int) -> int:
    best_p, best_c = trick[0]
    for p, c in trick[1:]:
        cs, cr = c // 12, c % 12
        bs, br = best_c // 12, best_c % 12
        if (cs == bs and cr > br) or (cs == trump and bs != trump):
            best_p, best_c = p, c
    return best_p


def load_policy(args, device):
    if args.opps == "heuristic":
        return heuristic_policy
    model = CardTransformer(obs_size=VecEnv.OBS_SIZE).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return make_model_policy(model, device, greedy=not args.sample)


def get_hs(spec: str, idx: int, rng: np.random.Generator) -> int:
    if spec == "match":
        return MATCH_SCHEDULE[idx] if idx < len(MATCH_SCHEDULE) else 1
    if spec == "random":
        return int(rng.integers(1, 9))
    return int(spec)


def prompt_bid(human, cur_hs, trump, hand, legal, bids, bid_order) -> int:
    legal_list = [int(x) for x in legal]
    legal_set = set(legal_list)
    banned = [b for b in range(cur_hs + 1) if b not in legal_set]

    if bid_order:
        shown = "  ".join(f"S{p}:{bids[p]}" for p in bid_order)
        print(f"Bids so far: {shown}  (sum={sum(bids[p] for p in bid_order)}/{cur_hs})")
    print(f"Hand: {fmt_hand(hand, trump)}")

    note = f"  [hook blocks {','.join(map(str, banned))}]" if banned else ""
    while True:
        raw = input(f"S{human} bid {legal_list}{note} (q to quit): ").strip()
        if raw.lower() == "q":
            raise KeyboardInterrupt
        if raw.isdigit() and int(raw) in legal_set:
            return int(raw)
        print("Invalid bid.")


def prompt_card(human, trump, hand, legal, cur_trick, bids, won) -> int:
    board = "  ".join(
        f"{seat_label(s, human)}:{won[s]}/{bids[s]}" for s in range(6)
    )
    print(f"Won/Bid: {board}")
    if cur_trick:
        t_str = "  ".join(f"{seat_label(p, human)}:{fmt_card(c)}" for p, c in cur_trick)
        print(f"Trick:   {t_str}")

    legal_sorted = sort_cards(legal, trump)
    legal_set = set(legal_sorted)
    blocked = [int(c) for c in hand if int(c) not in legal_set]

    # Accept both ASCII (e.g. AH) and Unicode (e.g. A♥)
    by_name = {}
    for c in legal_sorted:
        s, r = c // 12, RANK_NAMES[c % 12]
        by_name[f"{r}{SUIT_KEYS[s]}"] = c
        by_name[f"{r}{SUIT_SYMS[s]}"] = c

    choices = "  ".join(f"[{i + 1}] {fmt_card(c)}" for i, c in enumerate(legal_sorted))
    print(f"Playable: {choices}")
    if blocked:
        print(f"Locked:   {fmt_hand(blocked, trump)}")

    hint = "Enter for [1], or q" if len(legal_sorted) == 1 else "index or card e.g. AH, or q"
    while True:
        raw = input(f"S{human} play ({hint}): ").strip()
        if raw.lower() == "q":
            raise KeyboardInterrupt
        if raw == "" and len(legal_sorted) == 1:
            return legal_sorted[0]
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(legal_sorted):
                return legal_sorted[idx]
        key = raw.upper()
        if key in by_name:
            return by_name[key]
        print("Invalid card.")


def print_round_summary(round_idx, total_rounds, cur_hs, trump, bids, won, rewards, totals, human):
    tag = f"{round_idx + 1}/{total_rounds}" if total_rounds else f"{round_idx + 1}"
    print(f"\n--- Round {tag} summary (h={cur_hs}, trump={fmt_trump(trump)}) ---")
    for s in range(6):
        name = seat_label(s, human)
        mark = "HIT" if won[s] == bids[s] else "MISS"
        print(
            f"  {name:8s} | bid {bids[s]} won {won[s]} ({mark:4s}) "
            f"| rnd {rewards[s]:+6.1f} | total {totals[s]:+7.1f}"
        )


def print_standings(totals, rounds_played, human):
    if rounds_played == 0:
        return
    print(f"\n=== Final standings ({rounds_played} rounds) ===")
    order = sorted(range(6), key=lambda s: totals[s], reverse=True)
    for rank, s in enumerate(order, 1):
        print(f"  {rank}. {seat_label(s, human):8s}  {totals[s]:+7.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpts/ckpt_iter1300.pt")
    ap.add_argument("--opps", choices=("ai", "heuristic"), default="ai")
    ap.add_argument("--seat", type=int, default=0, choices=range(6))
    ap.add_argument("--hs", default="match", help="match, random, or 1..8")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--sample", action="store_true", help="sample instead of greedy argmax")
    ap.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    ap.add_argument("--ascii", action="store_true", help="use C/D/H/S instead of suit symbols")
    args = ap.parse_args()

    init_display(args.no_color, args.ascii)

    if args.hs not in ("match", "random"):
        val = int(args.hs)
        if not 1 <= val <= 8:
            ap.error("--hs must be match, random, or 1..8")

    seed = int(np.random.SeedSequence().entropy % (2**31 - 1)) if args.seed is None else args.seed
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ai_policy = load_policy(args, device)
    env = VecEnv(1, seed=seed)

    obs = np.empty((1, VecEnv.OBS_SIZE), dtype=np.float32)
    mask = np.empty((1, 48), dtype=bool)
    phase = np.empty(1, dtype=bool)
    players = np.empty(1, dtype=np.int32)
    tc = np.empty((1, 8, 6), dtype=np.int8)
    ts = np.empty((1, 8, 6), dtype=np.int8)
    tw = np.empty((1, 8), dtype=np.int8)
    dones = np.empty(1, dtype=bool)
    rewards = np.empty((1, 6), dtype=np.float32)
    act_arr = np.empty(1, dtype=np.int32)
    next_hs_arr = np.empty(1, dtype=np.int32)

    cur_hs = get_hs(args.hs, 0, rng)
    next_hs_val = get_hs(args.hs, 1, rng)
    env.reset(np.array([cur_hs], dtype=np.int32), obs, mask, phase, players, tc, ts, tw)

    total_rounds = len(MATCH_SCHEDULE) if args.hs == "match" else None
    totals = np.zeros(6, dtype=np.float64)
    bids = [None] * 6
    bid_order = []
    won = [0] * 6
    cur_trick = []
    trick_num = 1
    round_idx = 0
    started_round = False

    opp_desc = "heuristic" if args.opps == "heuristic" else f"{args.ckpt} ({'sample' if args.sample else 'greedy'})"
    print(f"Playing as S{args.seat} vs 5x {opp_desc} | hs={args.hs} | seed={seed}")

    try:
        while True:
            p = int(players[0])
            was_play = bool(phase[0])
            trump = int(np.argmax(obs[0, 48:53])) - 1
            hand = np.flatnonzero(obs[0, :48] > 0.5)
            legal = np.flatnonzero(mask[0])

            if not started_round:
                tag = f"{round_idx + 1}/{total_rounds}" if total_rounds else f"{round_idx + 1}"
                print(f"\n=== Round {tag} | h={cur_hs} | Trump: {fmt_trump(trump)} ===")
                started_round = True

            if not was_play:
                if p == args.seat:
                    act = prompt_bid(args.seat, cur_hs, trump, hand, legal, bids, bid_order)
                else:
                    act = int(ai_policy(obs, tc, ts, tw, mask, phase)[0])
                    print(f"  S{p} bids {act}")
                bids[p] = act
                bid_order.append(p)
            else:
                if not cur_trick:
                    print(f"\n-- Trick {trick_num}/{cur_hs} (trump: {fmt_trump(trump)}) --")
                if p == args.seat:
                    act = prompt_card(args.seat, trump, hand, legal, cur_trick, bids, won)
                else:
                    act = int(ai_policy(obs, tc, ts, tw, mask, phase)[0])
                    print(f"  S{p}: {fmt_card(act)}")
                cur_trick.append((p, act))

            act_arr[0] = act
            next_hs_arr[0] = next_hs_val
            env.step(act_arr, next_hs_arr, obs, mask, phase, players, tc, ts, tw, dones, rewards)

            if not was_play and bool(phase[0]) and not bool(dones[0]):
                total_bids = sum(bids)
                summary = "  ".join(f"{seat_label(s, args.seat)}:{bids[s]}" for s in range(6))
                print(f"\nBids locked: {summary}  (sum={total_bids}/{cur_hs})")

            if was_play and len(cur_trick) == 6:
                w = trick_winner(cur_trick, trump)
                won[w] += 1
                print(f"  -> {seat_label(w, args.seat)} wins trick {trick_num}")
                cur_trick.clear()
                trick_num += 1

            if bool(dones[0]):
                r = rewards[0].copy()
                totals += r
                print_round_summary(round_idx, total_rounds, cur_hs, trump, bids, won, r, totals, args.seat)
                round_idx += 1
                if total_rounds is not None and round_idx >= total_rounds:
                    break
                raw = input("\nPress Enter for next round (q to quit): ").strip()
                if raw.lower() == "q":
                    break
                bids = [None] * 6
                bid_order.clear()
                won = [0] * 6
                trick_num = 1
                started_round = False
                cur_hs = next_hs_val
                next_hs_val = get_hs(args.hs, round_idx + 1, rng)
    except (KeyboardInterrupt, EOFError):
        print()

    print_standings(totals, round_idx, args.seat)


if __name__ == "__main__":
    main()