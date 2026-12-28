#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <random>

struct PlayRecord {
    int8_t seat = -1;
    int8_t card = -1;
};

struct GameState {
    static constexpr int OBS_SIZE = 165;

    std::mt19937 rng{std::random_device{}()};

    int handsize = 0;
    int dealer = 5; // first start_game() advances to seat 0
    int current_player = 0;
    int trump_suit = -1;
    int lead_suit = -1;
    int winning_card = -1;
    int winning_player = -1;
    int sum_bids = 0;
    int hands_played = 0;
    int cards_played = 0;
    bool phase = false; // false = bidding, true = playing
    bool done = false;
    
    std::array<uint64_t, 6> hands{};
    std::array<int, 6> bids{};
    std::array<int, 6> hands_won{};
    std::array<uint8_t, 6> voids{};
    std::array<std::array<PlayRecord, 6>, 8> trick_history{};
    std::array<int8_t, 8> trick_winner{};

    void seed(uint32_t s) {
        rng.seed(s);
    }

    void start_game(int hand_size) {
        assert(hand_size >= 1 && hand_size <= 8);
        handsize = hand_size;
        dealer = (dealer + 1) % 6;
        current_player = (dealer + 1) % 6;
        phase = false;
        done = false;

        sum_bids = 0;
        hands_played = 0;
        cards_played = 0;
        lead_suit = -1;
        winning_card = -1;
        winning_player = -1;

        hands.fill(0);
        bids.fill(-1);
        hands_won.fill(0);
        voids.fill(0);
        for (auto& trick : trick_history) {
            trick.fill(PlayRecord{-1, -1});
        }
        trick_winner.fill(-1);

        std::array<int, 48> deck{};
        std::iota(deck.begin(), deck.end(), 0);
        std::shuffle(deck.begin(), deck.end(), rng);

        int idx = 0;
        for (int i = 0; i < handsize; ++i) {
            for (int p = 0; p < 6; ++p) {
                hands[p] |= (1ULL << deck[idx++]);
            }
        }
        trump_suit = (idx < 48) ? (deck[idx] / 12) : -1;
    }

    std::array<bool, 9> get_bid_mask() const {
        assert(!phase && !done);
        std::array<bool, 9> mask{};
        std::fill_n(mask.begin(), handsize + 1, true);
        if (current_player == dealer && sum_bids <= handsize) {
            mask[handsize - sum_bids] = false;
        }
        return mask;
    }

    std::array<bool, 48> get_card_mask() const {
        assert(phase && !done);
        uint64_t hand = hands[current_player];
        uint64_t legal = hand;

        if (lead_suit != -1) {
            uint64_t lead_cards = hand & (0xFFFULL << (lead_suit * 12));
            if (lead_cards) {
                legal = lead_cards;
            } else if (trump_suit != -1) {
                uint64_t trump_cards = hand & (0xFFFULL << (trump_suit * 12));
                if (trump_cards) {
                    legal = trump_cards;
                }
            }
        }

        std::array<bool, 48> mask{};
        for (int c = 0; c < 48; ++c) {
            mask[c] = ((legal >> c) & 1ULL) != 0;
        }
        return mask;
    }

    bool next(int value) {
        assert(!done);

        if (!phase) {
            assert(value >= 0 && value < 9 && get_bid_mask()[value]);
            bids[current_player] = value;
            sum_bids += value;
            if (current_player == dealer) {
                phase = true;
                assert(sum_bids != handsize);
            }
            current_player = (current_player + 1) % 6;
            return false;
        }

        assert(value >= 0 && value < 48 && get_card_mask()[value]);
        hands[current_player] &= ~(1ULL << value);
        trick_history[hands_played][cards_played] = {
            static_cast<int8_t>(current_player),
            static_cast<int8_t>(value),
        };

        int rank = value % 12;
        int suit = value / 12;

        if (cards_played == 0) {
            lead_suit = suit;
            winning_card = value;
            winning_player = current_player;
        } else {
            int win_rank = winning_card % 12;
            int win_suit = winning_card / 12;
            if (suit == win_suit ? rank > win_rank : suit == trump_suit) {
                winning_card = value;
                winning_player = current_player;
            }
            if (suit != lead_suit) {
                voids[current_player] |= static_cast<uint8_t>(1u << lead_suit);
                if (trump_suit != -1 && suit != trump_suit) {
                    voids[current_player] |= static_cast<uint8_t>(1u << trump_suit);
                }
            }
        }

        cards_played++;

        if (cards_played != 6) {
            current_player = (current_player + 1) % 6;
        } else {
            trick_winner[hands_played] = static_cast<int8_t>(winning_player);
            cards_played = 0;
            current_player = winning_player;
            hands_won[current_player]++;
            hands_played++;
            lead_suit = -1;
            winning_card = -1;
            winning_player = -1;
            if (hands_played == handsize) {
                done = true;
            }
        }
        return done;
    }

    std::array<float, 6> get_score() const {
        assert(done);
        std::array<float, 6> rewards{};
        for (int i = 0; i < 6; ++i) {
            rewards[i] = (bids[i] == hands_won[i])
                ? static_cast<float>(hands_won[i] + 5)
                : static_cast<float>(-std::abs(bids[i] - hands_won[i]));
        }
        return rewards;
    }

    std::array<float, OBS_SIZE> get_static_obs() const {
        std::array<float, OBS_SIZE> obs{};
        int k = 0;

        uint64_t my_hand = hands[current_player];
        for (int c = 0; c < 48; ++c) {
            obs[k++] = ((my_hand >> c) & 1ULL) ? 1.0f : 0.0f;
        }

        obs[k + trump_suit + 1] = 1.0f;
        k += 5;
        obs[k + lead_suit + 1] = 1.0f;
        k += 5;

        if (winning_card != -1) {
            obs[k + winning_card] = 1.0f;
        }
        k += 48;
        if (winning_player != -1) {
            obs[k + (winning_player - current_player + 6) % 6] = 1.0f;
        }
        k += 6;

        for (int i = 0; i < 6; ++i) {
            int p = (current_player + i) % 6;
            obs[k++] = (bids[p] != -1) ? 1.0f : 0.0f;
            obs[k++] = (bids[p] != -1) ? (bids[p] / 8.0f) : 0.0f;
            obs[k++] = hands_won[p] / 8.0f;
            for (int s = 0; s < 4; ++s) {
                obs[k++] = ((voids[p] >> s) & 1) ? 1.0f : 0.0f;
            }
            obs[k++] = (p == dealer) ? 1.0f : 0.0f;
        }

        obs[k++] = handsize / 8.0f;
        obs[k++] = hands_played / 8.0f;
        obs[k++] = cards_played / 5.0f;
        obs[k++] = sum_bids / 48.0f;
        obs[k++] = phase ? 1.0f : 0.0f;


        assert(k == OBS_SIZE);
        return obs;
    }
};