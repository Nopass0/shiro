// Exact marginal probabilities and reverse derivatives for Trial.commit's jump guard.
// Only the CPU training harness loads this code. It is not a runtime extension.
#include <array>
#include <cstddef>

namespace {
constexpr int gap = 9, limit = 160;

void forward(int t, const float* p, const float* ground, float* start, float* down, float* ready) {
    // A launch is unavailable after any of eight pairwise exclusive recent launches.
    // Also exclude an uninterrupted key still down since at least nine ticks ago.
    float free = 0;
    if (t >= gap - 1) {
        free = 1;
        float held = t >= gap ? down[t-gap] : 0;
        for (int s = t-gap+1; s < t; ++s) {
            free -= start[s];
            held *= p[s];
        }
        free -= held;
    }
    ready[t] = free * ground[t];
    start[t] = p[t] * ready[t];
    down[t] = start[t] + (t > 0 ? down[t-1] * p[t] : 0);
}

void reverse(int n, const float* p, const float* ground, const float* down, const float* ready,
             const float* df, const float* dh, float* out) {
    std::array<float,limit> a{}, b{};
    for (int t=n-1; t >= 0; --t) {
        float h = b[t] + dh[t], f = a[t] + df[t] + h;
        out[t] += f * ready[t] + (t > 0 ? h * down[t-1] : 0);
        if (t > 0) b[t-1] += p[t] * h;
        if (t < gap-1) continue;
        float z = p[t] * ground[t] * f, q = z;
        for (int s=t-gap+1; s<t; ++s) {
            a[s] -= z;
            q *= p[s];
        }
        if (t < gap) continue;
        b[t-gap] -= q;
        float v = z * down[t-gap];
        if (v == 0) continue;
        // Products excluding p[s] avoid 0/0 where a frame was suppressed.
        for (int s=t-gap+1; s<t; ++s) {
            float d = v;
            for (int j=t-gap+1; j<t; ++j) if (s != j) d *= p[j];
            out[s] -= d;
        }
    }
}
}  // namespace

extern "C" int shiro_guard(int rows, int n, const float* p, const float* support,
                           float* start, float* down, float* ready, const float* df,
                           const float* dh, float* out) {
    if (n<1 || n>limit || rows<1 || !p || !support || !start || !down || !ready ||
        (out && (!df || !dh))) return 1;
    for (int i=0; i<rows; ++i) {
        const auto k = static_cast<std::size_t>(i)*n;
        if (out) reverse(n, p+k, support+k, down+k, ready+k, df+k, dh+k, out+k);
        else for (int t=0; t<n; ++t) forward(t, p+k, support+k, start+k, down+k, ready+k);
    }
    return 0;
}
