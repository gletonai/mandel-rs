// CUDA compute kernels for mandel-rs.
//
// Compiled to PTX by build.rs. The Rust backend loads the module with cudarc
// and launches the extern "C" entry points below. The math and the
// progressive-chunk semantics match src/fractal.rs and
// shaders/compute_*.comp.
//
// No CUDA headers are needed: only built-in types and atomic/barrier
// intrinsics are used.

#define TWO 2.0

template <class T>
struct Point {
    T zx, zy;
    unsigned int iterations;
    unsigned int pathIterations;
    unsigned int hits;
};

static_assert(sizeof(Point<float>) == 20, "PointF layout must match the shaders");
static_assert(sizeof(Point<double>) == 32, "PointD layout must match the shaders");

__device__ __forceinline__ bool escaped(float zx, float zy) {
    return zx * zx + zy * zy > 4.0f;
}

__device__ __forceinline__ bool escaped(double zx, double zy) {
    return zx * zx + zy * zy > 4.0;
}

template <class T>
__device__ __forceinline__ T dev_floor(T v);

template <>
__device__ __forceinline__ float dev_floor<float>(float v) {
    return floorf(v);
}

template <>
__device__ __forceinline__ double dev_floor<double>(double v) {
    return floor(v);
}

__device__ __forceinline__ unsigned int pcgHash(unsigned int v) {
    unsigned int state = v * 747796405u + 2891336453u;
    unsigned int word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ __forceinline__ float nextUniform(unsigned int &state) {
    state = state * 747796405u + 2891336453u;
    unsigned int word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    unsigned int r = (word >> 22u) ^ word;
    return (float(r) + 0.5f) * (1.0f / 4294967296.0f);
}

__device__ __forceinline__ unsigned int packColor(float intensity) {
    float i = intensity < 0.0f ? 0.0f : (intensity > 1.0f ? 1.0f : intensity);
    unsigned int b = (unsigned int)(0.7f * i * 255.0f);
    unsigned int g = (unsigned int)(i * 255.0f);
    unsigned int r = (unsigned int)(0.3f * i * 255.0f);
    return b | (g << 8) | (r << 16) | (0xffu << 24);
}

template <class T>
__device__ void iterateEscape(Point<T> *p, T cx, T cy, T zx, T zy,
                              unsigned int begin, unsigned int end) {
    unsigned int i = begin;
    if (begin == 0u || begin == p->iterations) {
        for (;;) {
            if (i >= end || escaped(zx, zy)) {
                p->iterations = i;
                p->zx = zx;
                p->zy = zy;
                break;
            }
            T t = zx * zx - zy * zy + cx;
            zy = (T)TWO * zx * zy + cy;
            zx = t;
            ++i;
        }
    }
}

template <class T>
__device__ void mandelbrotBody(Point<T> *points, unsigned int w, unsigned int h,
                               T d, T c0x, T c0y, T z0x, T z0y,
                               unsigned int begin, unsigned int end) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h) return;
    unsigned int x = idx % w;
    unsigned int y = idx / w;

    Point<T> p = points[idx];
    T cx = c0x + (T)x * d;
    T cy = c0y - (T)y * d;
    T zx = (begin == 0u) ? z0x : p.zx;
    T zy = (begin == 0u) ? z0y : p.zy;
    iterateEscape(&p, cx, cy, zx, zy, begin, end);
    points[idx] = p;
}

template <class T>
__device__ void juliaBody(Point<T> *points, unsigned int w, unsigned int h,
                          T d, T c0x, T c0y, T z0x, T z0y,
                          unsigned int begin, unsigned int end) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h) return;
    unsigned int x = idx % w;
    unsigned int y = idx / w;

    Point<T> p = points[idx];
    T zx = (begin == 0u) ? (z0x + (T)x * d) : p.zx;
    T zy = (begin == 0u) ? (z0y - (T)y * d) : p.zy;
    iterateEscape(&p, c0x, c0y, zx, zy, begin, end);
    points[idx] = p;
}

// Scatter-only logistic pass. The standard Mandelbrot kernel runs first (as in
// the C++ code) to fill in `iterations`; here c is real (one value per column)
// and z starts from the constant z0 for every pixel, producing the classic
// bifurcation tree.
template <class T>
__device__ void logisticBody(Point<T> *points, unsigned int w, unsigned int h,
                             T c0x, T c0y, T z0x, T z0y, T d,
                             unsigned int end) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h) return;
    unsigned int x = idx % w;

    Point<T> p = points[idx];
    if (p.iterations < end && p.pathIterations < end) {
        T c = c0x + (T)x * d;
        T zx = z0x;
        T zy = z0y;
        for (unsigned int pi = 0u; pi < end; ++pi) {
            // pi == 0 is the initial z0 transient, not part of the map;
            // plotting it on every orbit would draw a spurious horizontal line.
            if (pi > 0 && pi >= p.pathIterations) {
                int hx = (int)dev_floor((c - c0x) / d);
                int hy = (int)dev_floor((c0y - zx) / d);
                if (hx >= 0 && hx < (int)w && hy >= 0 && hy < (int)h)
                    atomicAdd(&points[(unsigned int)hy * w + (unsigned int)hx].hits, 1u);
            }
            T t = zx * zx - zy * zy + c;
            zy = (T)TWO * zx * zy;
            zx = t;
        }
        p.pathIterations = end;
    }

    points[idx].pathIterations = p.pathIterations;
}

template <class T, bool ANTI>
__device__ void buddhaBody(Point<T> *points, unsigned int w, unsigned int h,
                           T c0x, T c0y, T z0x, T z0y, T d,
                           T minx, T maxx, T miny, T maxy,
                           unsigned int end, unsigned int seed,
                           unsigned int samples) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = w * h;
    if (tid >= total) return;

    unsigned int rng = pcgHash(seed ^ (tid * 2654435761u));
    for (unsigned int s = 0u; s < samples; ++s) {
        T cr = minx + (maxx - minx) * (T)nextUniform(rng);
        T ci = miny + (maxy - miny) * (T)nextUniform(rng);

        T zx = z0x;
        T zy = z0y;
        unsigned int it = 0u;
        for (; it < end; ++it) {
            if (escaped(zx, zy)) break;
            T t = zx * zx - zy * zy + cr;
            zy = (T)TWO * zx * zy + ci;
            zx = t;
        }

        bool accumulate;
        unsigned int limit;
        if (ANTI) {
            accumulate = (it >= end);
            limit = end;
        } else {
            accumulate = (it < end && it >= 5u);
            limit = it;
        }
        if (!accumulate) continue;

        zx = z0x;
        zy = z0y;
        // The first point is the z0 parameter, shared by every orbit; plotting
        // it would dominate the max-hit normalisation.
        for (unsigned int i = 0u; i < limit; ++i) {
            if (i > 0u) {
                int px = (int)dev_floor((zx - c0x) / d);
                int py = (int)dev_floor((c0y - zy) / d);
                if (px >= 0 && px < (int)w && py >= 0 && py < (int)h)
                    atomicAdd(&points[(unsigned int)py * w + (unsigned int)px].hits, 1u);
            }
            T t = zx * zx - zy * zy + cr;
            zy = (T)TWO * zx * zy + ci;
            zx = t;
        }
    }
}

template <class T>
__device__ void paintEscapeBody(const Point<T> *points, unsigned int *out,
                                unsigned int w, unsigned int h,
                                unsigned int maxIter) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h) return;
    float intensity = (float)points[idx].iterations / (float)maxIter;
    out[idx] = packColor(intensity);
}

template <class T>
__device__ void paintHitsBody(const Point<T> *points, const unsigned int *maxHit,
                              unsigned int *out, unsigned int total) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned int maximum = *maxHit;
    float intensity = maximum > 0u
        ? sqrtf((float)points[idx].hits / (float)maximum)
        : 0.0f;
    out[idx] = packColor(intensity);
}

template <class T>
__device__ void maxHitsBody(const Point<T> *points, unsigned int *maxHit,
                            unsigned int n) {
    __shared__ unsigned int sm[256];
    unsigned int tid = threadIdx.x;
    unsigned int local = 0u;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x) {
        unsigned int hits = points[i].hits;
        local = local > hits ? local : hits;
    }
    sm[tid] = local;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            unsigned int other = sm[tid + stride];
            sm[tid] = sm[tid] > other ? sm[tid] : other;
        }
        __syncthreads();
    }
    if (tid == 0u) atomicMax(maxHit, sm[0]);
}

// ---------------------------------------------------------------------------
// extern "C" entry points (no C++ name mangling, so cudarc can load them).
// ---------------------------------------------------------------------------

#define DEFINE_ESCAPE_KERNELS(suffix, T)                                      \
    extern "C" __global__ void mandelbrot_##suffix(                           \
        Point<T> *points, unsigned int w, unsigned int h, T d, T c0x, T c0y, \
        T z0x, T z0y, unsigned int begin, unsigned int end) {                \
        mandelbrotBody<T>(points, w, h, d, c0x, c0y, z0x, z0y, begin, end);   \
    }                                                                         \
    extern "C" __global__ void julia_##suffix(                                \
        Point<T> *points, unsigned int w, unsigned int h, T d, T c0x, T c0y, \
        T z0x, T z0y, unsigned int begin, unsigned int end) {                \
        juliaBody<T>(points, w, h, d, c0x, c0y, z0x, z0y, begin, end);        \
    }                                                                         \
    extern "C" __global__ void logistic_##suffix(                             \
        Point<T> *points, unsigned int w, unsigned int h, T c0x, T c0y,      \
        T z0x, T z0y, T d, unsigned int end) {                               \
        logisticBody<T>(points, w, h, c0x, c0y, z0x, z0y, d, end);            \
    }                                                                         \
    extern "C" __global__ void buddha_##suffix(                               \
        Point<T> *points, unsigned int w, unsigned int h, T c0x, T c0y,      \
        T z0x, T z0y, T d, T minx, T maxx, T miny, T maxy,                   \
        unsigned int end, unsigned int seed, unsigned int samples) {         \
        buddhaBody<T, false>(points, w, h, c0x, c0y, z0x, z0y, d, minx,       \
                             maxx, miny, maxy, end, seed, samples);           \
    }                                                                         \
    extern "C" __global__ void antibuddha_##suffix(                           \
        Point<T> *points, unsigned int w, unsigned int h, T c0x, T c0y,      \
        T z0x, T z0y, T d, T minx, T maxx, T miny, T maxy,                   \
        unsigned int end, unsigned int seed, unsigned int samples) {         \
        buddhaBody<T, true>(points, w, h, c0x, c0y, z0x, z0y, d, minx,        \
                            maxx, miny, maxy, end, seed, samples);            \
    }                                                                         \
    extern "C" __global__ void paint_escape_##suffix(                         \
        const Point<T> *points, unsigned int *out, unsigned int w,           \
        unsigned int h, unsigned int maxIter) {                               \
        paintEscapeBody<T>(points, out, w, h, maxIter);                       \
    }                                                                         \
    extern "C" __global__ void paint_hits_##suffix(                           \
        const Point<T> *points, const unsigned int *maxHit, unsigned int *out,\
        unsigned int total) {                                                 \
        paintHitsBody<T>(points, maxHit, out, total);                         \
    }                                                                         \
    extern "C" __global__ void max_hits_##suffix(                             \
        const Point<T> *points, unsigned int *maxHit, unsigned int n) {      \
        maxHitsBody<T>(points, maxHit, n);                                    \
    }

DEFINE_ESCAPE_KERNELS(f32, float)
DEFINE_ESCAPE_KERNELS(f64, double)
