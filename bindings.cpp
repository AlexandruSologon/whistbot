#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "game_state.hpp"

namespace py = pybind11;

struct VecEnv {
    std::vector<GameState> envs;
    static constexpr int OBS_SIZE = GameState::OBS_SIZE;

    explicit VecEnv(int n, int64_t seed = -1) {
        if (n <= 0) {
            throw std::invalid_argument("n must be positive");
        }
        envs.resize(static_cast<size_t>(n));
        if (seed >= 0) {
            uint32_t base = static_cast<uint32_t>(seed);
            for (int i = 0; i < n; ++i) {
                envs[i].seed(base + static_cast<uint32_t>(i));
            }
        }
    }

    void write_state(
        int i,
        float* obs,
        bool* mask,
        bool* phase,
        int32_t* players,
        int8_t* trick_cards,
        int8_t* trick_seats,
        int8_t* trick_winners
    ) const {
        const GameState& g = envs[i];
        size_t idx_base = static_cast<size_t>(i);

        auto o = g.get_static_obs();
        std::memcpy(obs + idx_base * OBS_SIZE, o.data(), sizeof(float) * OBS_SIZE);

        bool* m = mask + idx_base * 48;
        if (!g.phase) {
            std::memset(m, 0, sizeof(bool) * 48);
            auto bm = g.get_bid_mask();
            std::memcpy(m, bm.data(), sizeof(bool) * 9);
        } else {
            auto cm = g.get_card_mask();
            std::memcpy(m, cm.data(), sizeof(bool) * 48);
        }

        phase[i] = g.phase;
        players[i] = g.current_player;

        int8_t* tc = trick_cards + idx_base * 48;
        int8_t* ts = trick_seats + idx_base * 48;
        int8_t* tw = trick_winners + idx_base * 8;

        for (int t = 0; t < 8; ++t) {
            int8_t w = g.trick_winner[t];
            tw[t] = (w != -1)
                ? static_cast<int8_t>((w - g.current_player + 6) % 6)
                : static_cast<int8_t>(-1);
            for (int pos = 0; pos < 6; ++pos) {
                const auto& rec = g.trick_history[t][pos];
                int slot = t * 6 + pos;
                tc[slot] = rec.card;
                ts[slot] = (rec.seat != -1)
                    ? static_cast<int8_t>((rec.seat - g.current_player + 6) % 6)
                    : static_cast<int8_t>(-1);
            }
        }
    }

    void check_state_buffers(
        size_t n,
        const py::array_t<float, py::array::c_style>& obs,
        const py::array_t<bool, py::array::c_style>& mask,
        const py::array_t<bool, py::array::c_style>& phase,
        const py::array_t<int32_t, py::array::c_style>& players,
        const py::array_t<int8_t, py::array::c_style>& trick_cards,
        const py::array_t<int8_t, py::array::c_style>& trick_seats,
        const py::array_t<int8_t, py::array::c_style>& trick_winners
    ) const {
        if (static_cast<size_t>(obs.size()) != n * OBS_SIZE ||
            static_cast<size_t>(mask.size()) != n * 48 ||
            static_cast<size_t>(phase.size()) != n ||
            static_cast<size_t>(players.size()) != n ||
            static_cast<size_t>(trick_cards.size()) != n * 48 ||
            static_cast<size_t>(trick_seats.size()) != n * 48 ||
            static_cast<size_t>(trick_winners.size()) != n * 8) {
            throw std::runtime_error("Buffer size mismatch");
        }
    }

    void reset(
        py::array_t<int32_t, py::array::c_style> hand_sizes,
        py::array_t<float, py::array::c_style> obs,
        py::array_t<bool, py::array::c_style> mask,
        py::array_t<bool, py::array::c_style> phase,
        py::array_t<int32_t, py::array::c_style> players,
        py::array_t<int8_t, py::array::c_style> trick_cards,
        py::array_t<int8_t, py::array::c_style> trick_seats,
        py::array_t<int8_t, py::array::c_style> trick_winners
    ) {
        size_t n = envs.size();
        if (static_cast<size_t>(hand_sizes.size()) != n) {
            throw std::runtime_error("hand_sizes size mismatch");
        }
        check_state_buffers(n, obs, mask, phase, players, trick_cards, trick_seats, trick_winners);

        const int32_t* hs_p = hand_sizes.data();
        float* obs_p = obs.mutable_data();
        bool* mask_p = mask.mutable_data();
        bool* phase_p = phase.mutable_data();
        int32_t* pl_p = players.mutable_data();
        int8_t* tc_p = trick_cards.mutable_data();
        int8_t* ts_p = trick_seats.mutable_data();
        int8_t* tw_p = trick_winners.mutable_data();

        for (int i = 0; i < static_cast<int>(n); ++i) {
            envs[i].start_game(hs_p[i]);
            write_state(i, obs_p, mask_p, phase_p, pl_p, tc_p, ts_p, tw_p);
        }
    }

    void step(
        py::array_t<int32_t, py::array::c_style> actions,
        py::array_t<int32_t, py::array::c_style> next_hand_sizes,
        py::array_t<float, py::array::c_style> obs,
        py::array_t<bool, py::array::c_style> mask,
        py::array_t<bool, py::array::c_style> phase,
        py::array_t<int32_t, py::array::c_style> players,
        py::array_t<int8_t, py::array::c_style> trick_cards,
        py::array_t<int8_t, py::array::c_style> trick_seats,
        py::array_t<int8_t, py::array::c_style> trick_winners,
        py::array_t<bool, py::array::c_style> dones,
        py::array_t<float, py::array::c_style> rewards
    ) {
        size_t n = envs.size();
        if (static_cast<size_t>(actions.size()) != n ||
            static_cast<size_t>(next_hand_sizes.size()) != n ||
            static_cast<size_t>(dones.size()) != n ||
            static_cast<size_t>(rewards.size()) != n * 6) {
            throw std::runtime_error("Buffer size mismatch");
        }
        check_state_buffers(n, obs, mask, phase, players, trick_cards, trick_seats, trick_winners);

        const int32_t* act_p = actions.data();
        const int32_t* hs_p = next_hand_sizes.data();
        float* obs_p = obs.mutable_data();
        bool* mask_p = mask.mutable_data();
        bool* phase_p = phase.mutable_data();
        int32_t* pl_p = players.mutable_data();
        int8_t* tc_p = trick_cards.mutable_data();
        int8_t* ts_p = trick_seats.mutable_data();
        int8_t* tw_p = trick_winners.mutable_data();
        bool* done_p = dones.mutable_data();
        float* rew_p = rewards.mutable_data();

        for (int i = 0; i < static_cast<int>(n); ++i) {
            bool done = envs[i].next(act_p[i]);
            done_p[i] = done;
            float* r_dst = rew_p + static_cast<size_t>(i) * 6;
            if (done) {
                auto r = envs[i].get_score();
                std::memcpy(r_dst, r.data(), sizeof(float) * 6);
                envs[i].start_game(hs_p[i]);
            } else {
                std::memset(r_dst, 0, sizeof(float) * 6);
            }
            write_state(i, obs_p, mask_p, phase_p, pl_p, tc_p, ts_p, tw_p);
        }
    }
};

PYBIND11_MODULE(card_env, m) {
    py::class_<VecEnv>(m, "VecEnv")
        .def(py::init<int, int64_t>(), py::arg("n"), py::arg("seed") = -1)
        .def_readonly_static("OBS_SIZE", &VecEnv::OBS_SIZE)
        .def("reset", &VecEnv::reset)
        .def("step", &VecEnv::step);
}