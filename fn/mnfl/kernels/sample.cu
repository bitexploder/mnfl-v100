#include "fn/mnfl/kernels/sample.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace fn::mnfl {

namespace {

bool check_cu(cudaError_t rc, const char * op, std::string & err) {
    if (rc == cudaSuccess) return true;
    err = std::string("sample ") + op + ": " + cudaGetErrorString(rc);
    return false;
}

__host__ __device__ __forceinline__ bool better_cand(float a, int32_t ia, float b, int32_t ib) {
    return a > b || (a == b && ia < ib);
}

constexpr int32_t kPartThreads = 256;
constexpr int32_t kPartEach    = sample_chunk / kPartThreads; // 8

__global__ void __launch_bounds__(kPartThreads)
sample_part_kernel(const float * __restrict__ logits, int32_t vocab_n, int32_t k,
                   sample_cands * __restrict__ part, int32_t n_parts) {
    __shared__ float   s_v[sample_chunk];
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_nf[8];
    __shared__ int32_t s_win;

    const int32_t p    = static_cast<int32_t>(blockIdx.x);
    const int32_t row  = static_cast<int32_t>(blockIdx.y);
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    const float * x  = logits + static_cast<int64_t>(row) * vocab_n;
    const int32_t i0 = p * sample_chunk;
    const int32_t m  = (vocab_n - i0 < sample_chunk) ? (vocab_n - i0) : sample_chunk;
    sample_cands & o = part[static_cast<int64_t>(row) * n_parts + p];

    int32_t bad = 0;
#pragma unroll
    for (int32_t j = 0; j < kPartEach; ++j) {
        const int32_t idx = tid + kPartThreads * j;
        const float   val = (idx < m) ? __ldg(x + i0 + idx) : __int_as_float(0x7fc00000);
        if (idx < m && !isfinite(val)) ++bad;
        s_v[idx] = val;
    }
    for (int32_t off = 16; off > 0; off >>= 1) bad += __shfl_xor_sync(0xffffffffu, bad, off);
    if (lane == 0) s_nf[warp] = bad;
    __syncthreads();

    float   bv = 0.0f;
    int32_t bi = -1;
    auto rescan = [&]() {
        bi = -1;
        for (int32_t j = 0; j < kPartEach; ++j) {
            const int32_t idx = tid + kPartThreads * j;
            const float   val = s_v[idx];
            if (!isnan(val) && (bi < 0 || better_cand(val, idx, bv, bi))) {
                bv = val;
                bi = idx;
            }
        }
    };
    rescan();

    if (tid == 0) {
        int32_t tot = 0;
        for (int32_t w = 0; w < 8; ++w) tot += s_nf[w];
        o.nonfinite = tot;
    }

    int32_t got = 0;
    for (int32_t j = 0; j < k; ++j) {
        float   cv = bv;
        int32_t ci = bi;
        for (int32_t off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, cv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
            if (oi >= 0 && (ci < 0 || better_cand(ov, oi, cv, ci))) { cv = ov; ci = oi; }
        }
        if (lane == 0) { s_wv[warp] = cv; s_wi[warp] = ci; }
        __syncthreads();
        if (tid == 0) {
            float b = 0.0f; int32_t id = -1;
            for (int32_t w = 0; w < 8; ++w) {
                if (s_wi[w] >= 0 && (id < 0 || better_cand(s_wv[w], s_wi[w], b, id))) {
                    b = s_wv[w]; id = s_wi[w];
                }
            }
            s_win = id;
            if (id >= 0) { o.val[j] = b; o.id[j] = i0 + id; }
        }
        __syncthreads();
        const int32_t taken = s_win;
        if (taken < 0) break;
        ++got;
        if (taken == bi) {
            s_v[bi] = __int_as_float(0x7fc00000);
            rescan();
        }
    }
    if (tid == 0) o.n = got;
}

// 64 threads (2 warps) merge up to 64 sorted chunks -> exact top-k over vocab_half=131,072!
__global__ void __launch_bounds__(64)
sample_merge_kernel(const sample_cands * __restrict__ part, int32_t n_parts, int32_t vocab0,
                    int32_t k, sample_cands * __restrict__ out) {
    __shared__ float   s_wv[2];
    __shared__ int32_t s_wi[2];
    __shared__ int32_t s_nf[2];
    __shared__ int32_t s_win;

    const int32_t tid  = static_cast<int32_t>(threadIdx.x); // 0..63
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const sample_cands * mine = (tid < n_parts) ? (part + static_cast<int64_t>(blockIdx.x) * n_parts + tid) : nullptr;
    sample_cands & o = out[blockIdx.x];

    int32_t bad = mine ? mine->nonfinite : 0;
    for (int32_t off = 16; off > 0; off >>= 1) bad += __shfl_xor_sync(0xffffffffu, bad, off);
    if (lane == 0) s_nf[warp] = bad;
    __syncthreads();

    const int32_t len = mine ? mine->n : 0;
    int32_t h = 0, got = 0;
    for (int32_t j = 0; j < k; ++j) {
        const float   mv = (h < len) ? mine->val[h] : 0.0f;
        const int32_t mi = (h < len) ? mine->id[h]  : -1;
        float   cv = mv;
        int32_t ci = mi;
        for (int32_t off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, cv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
            if (oi >= 0 && (ci < 0 || better_cand(ov, oi, cv, ci))) { cv = ov; ci = oi; }
        }
        if (lane == 0) { s_wv[warp] = cv; s_wi[warp] = ci; }
        __syncthreads();
        if (tid == 0) {
            int32_t id = s_wi[0]; float b = s_wv[0];
            if (s_wi[1] >= 0 && (id < 0 || better_cand(s_wv[1], s_wi[1], b, id))) {
                b = s_wv[1]; id = s_wi[1];
            }
            s_win = id;
            if (id >= 0) { o.val[j] = b; o.id[j] = vocab0 + id; }
        }
        __syncthreads();
        if (s_win < 0) break;
        if (mi == s_win) ++h;
        ++got;
    }
    if (tid == 0) {
        o.n = got;
        o.nonfinite = s_nf[0] + s_nf[1];
    }
}

} // namespace

bool sample_workspace::init(int32_t device, int32_t n_rows, std::string & err) {
    release();
    if (n_rows <= 0) { err = "sample_workspace: invalid n_rows"; return false; }
    if (!check_cu(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    dev = device;
    max_rows = n_rows;
    if (!check_cu(cudaMalloc(&d_part, static_cast<size_t>(n_rows) * sample_max_parts * sizeof(sample_cands)), "malloc(part)", err) ||
        !check_cu(cudaMalloc(&d_out, static_cast<size_t>(n_rows) * sizeof(sample_cands)), "malloc(out)", err) ||
        !check_cu(cudaMallocHost(&h_out, static_cast<size_t>(n_rows) * sizeof(sample_cands)), "mallocHost(out)", err)) {
        release();
        return false;
    }
    return true;
}

void sample_workspace::release() {
    if (dev >= 0) {
        (void) cudaSetDevice(dev);
        if (d_part) (void) cudaFree(d_part);
        if (d_out)  (void) cudaFree(d_out);
    }
    if (h_out) (void) cudaFreeHost(h_out);
    d_part = d_out = h_out = nullptr;
    dev = -1;
    max_rows = 0;
}

bool launch_sample_candidates(int32_t dev, const float * d_logits, int32_t vocab0, int32_t vocab_n,
                              int32_t rows, int32_t k, sample_workspace & ws, void * stream, std::string & err) {
    const int32_t n_parts = (vocab_n + sample_chunk - 1) / sample_chunk;
    if (rows <= 0 || rows > ws.max_rows || k <= 0 || k > sample_max_k || vocab_n <= 0 || n_parts > sample_max_parts) {
        err = "launch_sample_candidates: invalid args";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto cs = static_cast<cudaStream_t>(stream);
    sample_part_kernel<<<dim3(n_parts, rows), kPartThreads, 0, cs>>>(d_logits, vocab_n, k, ws.d_part, n_parts);
    sample_merge_kernel<<<rows, 64, 0, cs>>>(ws.d_part, n_parts, vocab0, k, ws.d_out);
    if (!check_cu(cudaGetLastError(), "sample kernels", err)) return false;
    return check_cu(cudaMemcpyAsync(ws.h_out, ws.d_out, static_cast<size_t>(rows) * sizeof(sample_cands),
                                    cudaMemcpyDeviceToHost, cs), "sample D2H", err);
}

// ============================================================================
// Host Philox 4x32-10 & TP2 Merge / Pick / Speculative Acceptance
// ============================================================================

void philox_uniforms(uint64_t seed, uint64_t request, uint32_t position, uint32_t purpose, uint64_t & u0, uint64_t & u1) {
    uint32_t c0 = position, c1 = purpose;
    uint32_t c2 = static_cast<uint32_t>(request), c3 = static_cast<uint32_t>(request >> 32);
    uint32_t k0 = static_cast<uint32_t>(seed),    k1 = static_cast<uint32_t>(seed >> 32);
    for (int32_t r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
        c0 = n0; c1 = static_cast<uint32_t>(p1);
        c2 = n2; c3 = static_cast<uint32_t>(p0);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    u0 = (static_cast<uint64_t>(c0) << 32) | c1;
    u1 = (static_cast<uint64_t>(c2) << 32) | c3;
}

double philox_unit_double(uint64_t u) {
    return static_cast<double>(u >> 11) * (1.0 / 9007199254740992.0);
}

double sample_dist::prob(int32_t token) const {
    for (int32_t i = 0; i < n; ++i) if (id[i] == token) return p[i];
    return 0.0;
}

int32_t sample_greedy_merge(const sample_cands & a, const sample_cands & b) {
    if (a.n <= 0 && b.n <= 0) return -1;
    if (b.n <= 0) return a.id[0];
    if (a.n <= 0) return b.id[0];
    return better_cand(a.val[0], a.id[0], b.val[0], b.id[0]) ? a.id[0] : b.id[0];
}

void sample_distribution(const sample_cands & a, const sample_cands & b, const sample_params & p, sample_dist & out) {
    out = sample_dist{};
    if (p.force >= 0) { out.n = 1; out.id[0] = p.force; out.p[0] = 1.0; return; }
    if (p.temperature <= 0.0f || p.top_k == 1) {
        const int32_t best = sample_greedy_merge(a, b);
        if (best >= 0) { out.n = 1; out.id[0] = best; out.p[0] = 1.0; }
        return;
    }
    const int32_t lim = (p.top_k > 0 && p.top_k < sample_max_k) ? p.top_k : sample_max_k;
    float mv[sample_max_k]; int32_t mi[sample_max_k];
    int32_t ia = 0, ib = 0, n = 0;
    while (n < lim && (ia < a.n || ib < b.n)) {
        const bool take_a = (ib >= b.n) || (ia < a.n && better_cand(a.val[ia], a.id[ia], b.val[ib], b.id[ib]));
        mv[n] = take_a ? a.val[ia] : b.val[ib];
        mi[n] = take_a ? a.id[ia++] : b.id[ib++];
        ++n;
    }
    if (n == 0) return;

    const double inv_t = 1.0 / static_cast<double>(p.temperature);
    const double vmax  = static_cast<double>(mv[0]);
    double probs[sample_max_k];
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        probs[i] = std::exp((static_cast<double>(mv[i]) - vmax) * inv_t);
        sum += probs[i];
    }
    for (int32_t i = 0; i < n; ++i) probs[i] /= sum;

    // min_p filter (keep at least 1)
    int32_t keep = n;
    if (p.min_p > 0.0f) {
        const double thresh = static_cast<double>(p.min_p) * probs[0];
        keep = 1;
        while (keep < n && probs[keep] >= thresh) ++keep;
    }
    // top_p nucleus filter (keep at least 1)
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        double cum = 0.0;
        int32_t pk = 0;
        while (pk < keep) {
            cum += probs[pk++];
            if (cum >= static_cast<double>(p.top_p)) break;
        }
        keep = std::max<int32_t>(1, pk);
    }
    double nsum = 0.0;
    for (int32_t i = 0; i < keep; ++i) nsum += probs[i];
    out.n = keep;
    for (int32_t i = 0; i < keep; ++i) {
        out.id[i] = mi[i];
        out.p[i]  = probs[i] / nsum;
    }
}

int32_t sample_draw(const sample_dist & d, const sample_params & p, int64_t pos, philox_purpose purpose) {
    if (d.n <= 0) return -1;
    if (d.n == 1) return d.id[0];
    uint64_t u0 = 0, u1 = 0;
    philox_uniforms(p.seed, p.request, static_cast<uint32_t>(pos), static_cast<uint32_t>(purpose), u0, u1);
    const double u = philox_unit_double(u0);
    double cum = 0.0;
    for (int32_t i = 0; i < d.n; ++i) {
        cum += d.p[i];
        if (u < cum) return d.id[i];
    }
    return d.id[d.n - 1];
}

int32_t sample_pick(const sample_cands & a, const sample_cands & b, const sample_params & p, int64_t pos) {
    sample_dist d;
    sample_distribution(a, b, p, d);
    return sample_draw(d, p, pos, philox_purpose::pick);
}

int32_t sample_accept(const sample_cands * target_a, const sample_cands * target_b,
                      const int32_t * proposals, const sample_dist * q, int32_t n_prop,
                      const sample_params & p, int64_t first_pos, int32_t & next_token) {
    if (p.force >= 0) { next_token = p.force; return 0; }
    for (int32_t j = 0; j < n_prop; ++j) {
        const int64_t pos = first_pos + j;
        if (p.temperature <= 0.0f || p.top_k == 1) {
            const int32_t best = sample_greedy_merge(target_a[j], target_b[j]);
            if (best != proposals[j]) { next_token = best; return j; }
            continue;
        }
        sample_dist pd;
        sample_distribution(target_a[j], target_b[j], p, pd);
        const double px = pd.prob(proposals[j]);
        const double qx = q[j].prob(proposals[j]);
        uint64_t u0 = 0, u1 = 0;
        philox_uniforms(p.seed, p.request, static_cast<uint32_t>(pos), static_cast<uint32_t>(philox_purpose::accept), u0, u1);
        const double ratio = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
        if (philox_unit_double(u0) < ratio) continue;
        // Residual distribution max(p - q, 0)
        sample_dist res{};
        double rsum = 0.0;
        for (int32_t i = 0; i < pd.n; ++i) {
            const double diff = std::max(0.0, pd.p[i] - q[j].prob(pd.id[i]));
            if (diff > 0.0) { res.id[res.n] = pd.id[i]; res.p[res.n++] = diff; rsum += diff; }
        }
        if (rsum > 0.0) {
            for (int32_t i = 0; i < res.n; ++i) res.p[i] /= rsum;
            next_token = sample_draw(res, p, pos, philox_purpose::resid_pick);
        } else {
            next_token = sample_draw(pd, p, pos, philox_purpose::resid_pick);
        }
        return j;
    }
    next_token = sample_pick(target_a[n_prop], target_b[n_prop], p, first_pos + n_prop);
    return n_prop;
}

bool gpu_d2d_async(int32_t dev, void * dst, const void * src, size_t bytes, void * stream, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    return check_cu(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)),
                    "cudaMemcpyAsync(D2D)", err);
}

bool gpu_event_create(int32_t dev, void ** ev_out, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    cudaEvent_t ev = nullptr;
    if (!check_cu(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate", err)) return false;
    *ev_out = ev;
    return true;
}

void gpu_event_destroy(int32_t dev, void * ev) {
    if (!ev) return;
    (void) cudaSetDevice(dev);
    (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
}

bool gpu_event_record(int32_t dev, void * ev, void * stream, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    return check_cu(cudaEventRecord(static_cast<cudaEvent_t>(ev), static_cast<cudaStream_t>(stream)),
                    "cudaEventRecord", err);
}

bool gpu_stream_wait_event(int32_t dev, void * stream, void * ev, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    return check_cu(cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(ev), 0),
                    "cudaStreamWaitEvent", err);
}

bool gpu_graph_begin_capture(int32_t dev, void * stream, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    return check_cu(cudaStreamBeginCapture(static_cast<cudaStream_t>(stream), cudaStreamCaptureModeThreadLocal),
                    "cudaStreamBeginCapture", err);
}

bool gpu_graph_end_capture_pair(int32_t dev0, void * s0, int32_t dev1, void * s1,
                                void ** exec0_out, void ** exec1_out, std::string & err,
                                size_t * nodes0_out, size_t * nodes1_out) {
    *exec0_out = nullptr;
    *exec1_out = nullptr;
    if (nodes0_out) *nodes0_out = 0;
    if (nodes1_out) *nodes1_out = 0;
    cudaGraph_t g0 = nullptr;
    cudaGraph_t g1 = nullptr;
    std::string e0, e1;
    const bool ok0 = check_cu(cudaSetDevice(dev0), "cudaSetDevice", e0) &&
                     check_cu(cudaStreamEndCapture(static_cast<cudaStream_t>(s0), &g0), "cudaStreamEndCapture(0)", e0);
    const bool ok1 = check_cu(cudaSetDevice(dev1), "cudaSetDevice", e1) &&
                     check_cu(cudaStreamEndCapture(static_cast<cudaStream_t>(s1), &g1), "cudaStreamEndCapture(1)", e1);
    if (!ok0 || !ok1) {
        if (g0) { (void) cudaSetDevice(dev0); (void) cudaGraphDestroy(g0); }
        if (g1) { (void) cudaSetDevice(dev1); (void) cudaGraphDestroy(g1); }
        err = !ok0 ? e0 : e1;
        return false;
    }
    if (nodes0_out) {
        (void) cudaSetDevice(dev0);
        (void) cudaGraphGetNodes(g0, nullptr, nodes0_out);
    }
    if (nodes1_out) {
        (void) cudaSetDevice(dev1);
        (void) cudaGraphGetNodes(g1, nullptr, nodes1_out);
    }
    cudaGraphExec_t ex0 = nullptr;
    cudaGraphExec_t ex1 = nullptr;
    const bool i0 = check_cu(cudaSetDevice(dev0), "cudaSetDevice", e0) &&
                    check_cu(cudaGraphInstantiate(&ex0, g0, nullptr, nullptr, 0), "cudaGraphInstantiate(0)", e0);
    (void) cudaGraphDestroy(g0);
    const bool i1 = check_cu(cudaSetDevice(dev1), "cudaSetDevice", e1) &&
                    check_cu(cudaGraphInstantiate(&ex1, g1, nullptr, nullptr, 0), "cudaGraphInstantiate(1)", e1);
    (void) cudaGraphDestroy(g1);
    if (!i0 || !i1) {
        if (ex0) { (void) cudaSetDevice(dev0); (void) cudaGraphExecDestroy(ex0); }
        if (ex1) { (void) cudaSetDevice(dev1); (void) cudaGraphExecDestroy(ex1); }
        err = !i0 ? e0 : e1;
        return false;
    }
    *exec0_out = ex0;
    *exec1_out = ex1;
    return true;
}

bool gpu_graph_launch(int32_t dev, void * exec, void * stream, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    return check_cu(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), static_cast<cudaStream_t>(stream)),
                    "cudaGraphLaunch", err);
}

void gpu_graph_destroy(int32_t dev, void * exec) {
    if (!exec) return;
    if (dev >= 0) (void) cudaSetDevice(dev);
    (void) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec));
}

} // namespace fn::mnfl
