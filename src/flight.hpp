#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace grand::detail {
class Team;

struct FlightSnapshot {
    int cursor{}, write{}, next{}, elapsed{};
    std::array<double, 4> previous{};
    std::vector<double> input, history, output, carry;
    std::vector<float> pending;
    std::size_t byteSize() const noexcept {
        return sizeof(*this)
            + (input.capacity() + history.capacity() + output.capacity() + carry.capacity()) * sizeof(double)
            + pending.capacity() * sizeof(float);
    }
};

// Propagation during the finite interval before all wavefronts arrive.
// Every path has at least one hop of physical delay. Share one FFT per
// mechanical input among all receivers without delaying the output.
class Flight {
public:
    using Signals=std::array<float,4>;
    Flight(int inputs,int outputs,int sampleRate,int delay);
    void setKernel(int receiver,int input,const float* samples);
    Signals step(const float* forces,const Signals& tails,Team* team=nullptr) noexcept;
    // With empty delay lines, retain the exact FFT block boundary.
    void advanceSilence(int n) noexcept {
        next=(next+n)%delay;
        write=(write+(cursor+n)/hop)%parts;
        cursor=(cursor+n)%hop;
    }
    void reset() noexcept;
    void saveSnapshot(FlightSnapshot& out) const;
    void loadSnapshot(const FlightSnapshot& in);

private:
    int count,channels,delay,hop=1,parts{},stride{},cursor{},write{},next{};
    std::vector<int> order;
    std::vector<double> cosine,sine;
    struct Scratch { std::vector<double> re,im; };
    std::array<Scratch,8> buffers;
    std::vector<double> input,history,kernel,output,carry;
    std::vector<float> pending;
    std::array<int,4> arrival{};
    int elapsed{};
    std::array<double,4> previous{};
    void transform(Scratch& scratch,bool inverse) noexcept;
    void forward(Scratch& scratch,const double* samples,double* bins) noexcept;
    void advance(Team* team) noexcept;
};

} // namespace grand::detail
