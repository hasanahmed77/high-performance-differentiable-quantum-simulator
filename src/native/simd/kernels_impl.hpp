// The vector kernels, written once over a vector type V. avx2.cpp and neon.cpp define V and then
// include this file inside an anonymous namespace, so each instruction set gets its own copy and
// no function compiled for AVX2 can be picked by the linker for a machine without it. For the same
// reason nothing here calls the standard library or kernels.hpp.
//
// V<T> holds V::width complex numbers as re, im, re, im, ... and provides load, store, gather,
// scatter, set1 (x, x, ...), alt (-x, x, ...), swap (re <-> im), mul and fma(a, b, c) = a * b + c.
// Wide<T> is the same for doubles read from T, for sums.

KETJET_INLINE std::uint64_t spread(std::uint64_t k, unsigned bit) {
    const std::uint64_t low = k & ((std::uint64_t{1} << bit) - 1);
    return ((k >> bit) << (bit + 1)) | low;
}

// The base indices of V::width neighbouring groups. When the lowest wire's stride is at least a
// vector (Contiguous), their amplitudes are next to each other in memory.
template <typename V, unsigned Bits, bool Contiguous>
struct Group {
    std::uint64_t base[V::width];

    KETJET_INLINE Group(std::uint64_t k, unsigned lo, unsigned hi) {
        for (unsigned i = 0; i < (Contiguous ? 1 : V::width); ++i) {
            base[i] = spread(k + i, lo);
            if (Bits == 2) base[i] = spread(base[i], hi);
        }
    }
    template <typename T>
    KETJET_INLINE typename V::reg load(const T* p, std::uint64_t off) const {
        if constexpr (Contiguous) {
            return V::load(p + 2 * (base[0] + off));
        } else {
            std::uint64_t at[V::width];
            for (unsigned i = 0; i < V::width; ++i) at[i] = 2 * (base[i] + off);
            return V::gather(p, at);
        }
    }
    template <typename T>
    KETJET_INLINE void store(T* p, std::uint64_t off, typename V::reg x) const {
        if constexpr (Contiguous) {
            V::store(p + 2 * (base[0] + off), x);
        } else {
            std::uint64_t at[V::width];
            for (unsigned i = 0; i < V::width; ++i) at[i] = 2 * (base[i] + off);
            V::scatter(p, at, x);
        }
    }
};

template <typename V>
KETJET_INLINE bool contiguous(unsigned lo) {
    return (std::uint64_t{1} << lo) >= V::width;
}

template <typename T, unsigned Bits, unsigned Dim, bool Contiguous>
void dense_loop(T* psi, std::uint64_t begin, std::uint64_t end, const Place& at, const T* m) {
    using V = Vec<T>;
    typename V::reg re[Dim * Dim], im[Dim * Dim];
    for (unsigned e = 0; e < Dim * Dim; ++e) {
        re[e] = V::set1(m[2 * e]);
        im[e] = V::alt(m[2 * e + 1]);
    }
    const Place place = at;
    for (std::uint64_t k = begin; k < end; k += V::width) {
        const Group<V, Bits, Contiguous> group(k, place.lo, place.hi);
        typename V::reg v[Dim], s[Dim], out[Dim];
        for (unsigned c = 0; c < Dim; ++c) {
            v[c] = group.load(psi, place.off[c]);
            s[c] = V::swap(v[c]);
        }
        for (unsigned r = 0; r < Dim; ++r) {
            // (re + i im)(x + i y) = re (x, y) + im (-y, x)
            typename V::reg sum = V::fma(im[r * Dim], s[0], V::mul(re[r * Dim], v[0]));
            for (unsigned c = 1; c < Dim; ++c) {
                sum = V::fma(re[r * Dim + c], v[c], sum);
                sum = V::fma(im[r * Dim + c], s[c], sum);
            }
            out[r] = sum;
        }
        for (unsigned r = 0; r < Dim; ++r) group.store(psi, place.off[r], out[r]);
    }
}

template <typename T, unsigned Bits, unsigned Dim>
void dense(T* psi, std::uint64_t begin, std::uint64_t end, const Place& at, const T* m) {
    if (contiguous<Vec<T>>(at.lo)) {
        dense_loop<T, Bits, Dim, true>(psi, begin, end, at, m);
    } else {
        dense_loop<T, Bits, Dim, false>(psi, begin, end, at, m);
    }
}

template <typename T, unsigned Bits, unsigned Count, bool Contiguous>
void perm_loop(T* psi, std::uint64_t begin, std::uint64_t end, const Place& from, const Place& to,
               const T* phase) {
    using V = Vec<T>;
    typename V::reg re[Count], im[Count];
    for (unsigned a = 0; a < Count; ++a) {
        re[a] = V::set1(phase[2 * a]);
        im[a] = V::alt(phase[2 * a + 1]);
    }
    const Place in = from, out = to;
    for (std::uint64_t k = begin; k < end; k += V::width) {
        const Group<V, Bits, Contiguous> group(k, in.lo, in.hi);
        typename V::reg v[Count];
        for (unsigned a = 0; a < Count; ++a) v[a] = group.load(psi, in.off[a]);
        for (unsigned a = 0; a < Count; ++a) {
            group.store(psi, out.off[a], V::fma(im[a], V::swap(v[a]), V::mul(re[a], v[a])));
        }
    }
}

template <typename T, unsigned Bits, bool Contiguous>
void perm_count(T* psi, std::uint64_t begin, std::uint64_t end, const Place& from, const Place& to,
                unsigned count, const T* phase) {
    switch (count) {
        case 1: return perm_loop<T, Bits, 1, Contiguous>(psi, begin, end, from, to, phase);
        case 2: return perm_loop<T, Bits, 2, Contiguous>(psi, begin, end, from, to, phase);
        case 3: return perm_loop<T, Bits, 3, Contiguous>(psi, begin, end, from, to, phase);
        case 4: return perm_loop<T, Bits, 4, Contiguous>(psi, begin, end, from, to, phase);
        default: return;
    }
}

template <typename T, unsigned Bits>
void perm(T* psi, std::uint64_t begin, std::uint64_t end, const Place& from, const Place& to,
          unsigned count, const T* phase) {
    if (contiguous<Vec<T>>(from.lo)) {
        perm_count<T, Bits, true>(psi, begin, end, from, to, count, phase);
    } else {
        perm_count<T, Bits, false>(psi, begin, end, from, to, count, phase);
    }
}

template <typename T, unsigned Bits, unsigned Dim, bool Diagonal, bool Contiguous>
void transition_loop(const T* bra, const T* ket, std::uint64_t begin, std::uint64_t end,
                     const Place& at, double* re, double* im) {
    using V = Wide<T>;
    constexpr unsigned entries = Diagonal ? Dim : Dim * Dim;
    typename V::reg same[entries], cross[entries];
    for (unsigned e = 0; e < entries; ++e) same[e] = cross[e] = V::set1(0);
    const Place place = at;
    for (std::uint64_t k = begin; k < end; k += V::width) {
        const Group<V, Bits, Contiguous> group(k, place.lo, place.hi);
        typename V::reg v[Dim], s[Dim];
        for (unsigned c = 0; c < Dim; ++c) {
            v[c] = group.load(ket, place.off[c]);
            s[c] = V::swap(v[c]);
        }
        for (unsigned r = 0; r < Dim; ++r) {
            const typename V::reg b = group.load(bra, place.off[r]);
            if constexpr (Diagonal) {
                same[r] = V::fma(b, v[r], same[r]);
                cross[r] = V::fma(b, s[r], cross[r]);
            } else {
                for (unsigned c = 0; c < Dim; ++c) {
                    same[r * Dim + c] = V::fma(b, v[c], same[r * Dim + c]);
                    cross[r * Dim + c] = V::fma(b, s[c], cross[r * Dim + c]);
                }
            }
        }
    }
    // conj(b) k = (br kr + bi ki) + i (br ki - bi kr)
    for (unsigned e = 0; e < entries; ++e) {
        const unsigned entry = Diagonal ? e * Dim + e : e;
        double x[2 * V::width], y[2 * V::width];
        V::store(x, same[e]);
        V::store(y, cross[e]);
        for (unsigned i = 0; i < V::width; ++i) {
            re[entry] += x[2 * i] + x[2 * i + 1];
            im[entry] += y[2 * i] - y[2 * i + 1];
        }
    }
}

template <typename T, unsigned Bits, unsigned Dim>
void transition(const T* bra, const T* ket, std::uint64_t begin, std::uint64_t end, const Place& at,
                bool diagonal, double* re, double* im) {
    if (contiguous<Wide<T>>(at.lo)) {
        if (diagonal) {
            transition_loop<T, Bits, Dim, true, true>(bra, ket, begin, end, at, re, im);
        } else {
            transition_loop<T, Bits, Dim, false, true>(bra, ket, begin, end, at, re, im);
        }
    } else {
        if (diagonal) {
            transition_loop<T, Bits, Dim, true, false>(bra, ket, begin, end, at, re, im);
        } else {
            transition_loop<T, Bits, Dim, false, false>(bra, ket, begin, end, at, re, im);
        }
    }
}

template <typename T>
double inner_re(const T* a, const T* b, std::uint64_t begin, std::uint64_t end) {
    using V = Wide<T>;
    constexpr unsigned lanes = 4;  // enough sums at once to hide the latency of an fma
    constexpr std::uint64_t step = lanes * V::width;
    typename V::reg sum[lanes];
    for (unsigned j = 0; j < lanes; ++j) sum[j] = V::set1(0);
    std::uint64_t i = begin;
    for (; i + step <= end; i += step) {
        for (unsigned j = 0; j < lanes; ++j) {
            const std::uint64_t at = 2 * (i + j * V::width);
            sum[j] = V::fma(V::load(a + at), V::load(b + at), sum[j]);
        }
    }
    double total = 0;
    for (unsigned j = 0; j < lanes; ++j) {
        double x[2 * V::width];
        V::store(x, sum[j]);
        for (unsigned e = 0; e < 2 * V::width; ++e) total += x[e];
    }
    for (std::uint64_t e = 2 * i; e < 2 * end; ++e) {
        total += static_cast<double>(a[e]) * static_cast<double>(b[e]);
    }
    return total;
}

template <typename T>
constexpr Kernels<T> table() {
    return {&dense<T, 1, 2>,      &dense<T, 2, 2>, &dense<T, 2, 4>,      &perm<T, 1>,
            &perm<T, 2>,          &transition<T, 1, 2>, &transition<T, 2, 4>, &inner_re<T>};
}
