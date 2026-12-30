// Spherical RootSIFT on the CPU, with threads. The same formulas as core.py, in one file without dependencies.
//
//   g++ -O3 -march=native -std=c++17 -pthread -shared -fPIC -fno-math-errno -fno-trapping-math -Wno-psabi native.cpp -o native.so
//
// Steps: blur by spherical harmonics, extrema of a difference of two blurs, refinement on equal angular steps, removal
// of duplicates, merging of sizes, gradients carried along great circles, orientation and histogram.
// The only entry point is spherical_sift_extract at the end. Vectors use the GCC and Clang vector extension.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <system_error>
#include <thread>
#include <vector>

namespace {
constexpr double PI = 3.14159265358979323846;
typedef double D8 __attribute__((vector_size(64)));
typedef int64_t I8 __attribute__((vector_size(64)));
typedef float F16 __attribute__((vector_size(64)));
typedef int32_t I16 __attribute__((vector_size(64)));
template <class T> using Array = std::vector<T>;

// Memory that is not set to zero, so the threads that fill it are the first to touch it.
template <class T> class Buffer {
 public:
  explicit Buffer(size_t n) : data(static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(ALIGN)))) {
  }
  T& operator[](size_t i) const { return data.get()[i]; }
  T* get() const { return data.get(); }

 private:
  static constexpr size_t ALIGN = 64;
  struct Free { void operator()(T* p) const { ::operator delete(p, std::align_val_t(ALIGN)); } };
  std::unique_ptr<T, Free> data;
};

inline D8 all(double x) { return D8{} + x; }
inline F16 allf(float x) { return F16{} + x; }
inline D8 where(I8 mask, D8 a, D8 b) { return (D8)(((I8)a & mask) | ((I8)b & ~mask)); }
inline F16 where(I16 mask, F16 a, F16 b) { return (F16)(((I16)a & mask) | ((I16)b & ~mask)); }
inline double sum(D8 v) {
  double s = 0;
  for (int i = 0; i < 8; i++) s += v[i];
  return s;
}

// ---------------------------------------------------------------- threads
class Pool {
 public:
  explicit Pool(int threads) {
    try {
      for (int i = 1; i < threads; i++) workers.emplace_back([this] { wait(); });
    } catch (const std::system_error&) {
      // the system gives no more threads: go on with those that started
    }
  }
  ~Pool() {
    { std::lock_guard<std::mutex> l(lock); stop = true; round++; }
    wake.notify_all();
    for (auto& w : workers) w.join();
  }
  // f(i) for 0 <= i < n, in any order
  void each(int n, const std::function<void(int)>& f) {
    if (workers.empty() || n < 2) {
      for (int i = 0; i < n; i++) f(i);
      return;
    }
    {
      std::lock_guard<std::mutex> l(lock);
      job = &f; count = n; next = 0; busy = int(workers.size()); round++;
    }
    wake.notify_all();
    work();
    std::unique_lock<std::mutex> l(lock);
    done.wait(l, [this] { return busy == 0; });
    if (error) {
      auto e = error;
      error = nullptr;
      std::rethrow_exception(e);
    }
  }

 private:
  void work() {
    try {
      for (int i; (i = next++) < count;) (*job)(i);
    } catch (...) {
      std::lock_guard<std::mutex> l(lock);
      error = std::current_exception();
    }
  }
  void wait() {
    for (int seen = 0;;) {
      {
        std::unique_lock<std::mutex> l(lock);
        wake.wait(l, [&] { return round != seen; });
        seen = round;
        if (stop) return;
      }
      work();
      std::lock_guard<std::mutex> l(lock);
      if (--busy == 0) done.notify_one();
    }
  }
  std::vector<std::thread> workers;
  std::mutex lock;
  std::condition_variable wake, done;
  const std::function<void(int)>* job = nullptr;
  std::exception_ptr error;
  std::atomic<int> next{0};
  int count = 0, busy = 0, round = 0;
  bool stop = false;
};

// ---------------------------------------------------------------- Fourier transform
// Eight complex transforms of length n at once (Stockham's order, so no reordering step).
struct Fourier {
  struct Stage { int radix, done, left; Array<double> c, s; };
  int n;
  Array<Stage> stages;
  explicit Fourier(int n) : n(n) {
    int rest = n, done = 1;
    auto add = [&](int p) {
      rest /= p;
      Stage t{p, done, rest, {}, {}};
      for (int j = 0; j < done; j++)
        for (int r = 0; r < p; r++) {
          double a = -2 * PI * (int64_t(j) * r) / (double(done) * p);
          t.c.push_back(std::cos(a));
          t.s.push_back(std::sin(a));
        }
      stages.push_back(std::move(t));
      done *= p;
    };
    while (rest % 4 == 0) add(4);
    for (int p = 2; rest > 1; p++)
      while (rest % p == 0) add(p);
  }
  // Transforms (re, im) in place. For the inverse without the factor 1 / n, swap re and im.
  void run(D8* re, D8* im, D8* re2, D8* im2) const {
    D8 *a = re, *b = im, *c = re2, *d = im2;
    for (const Stage& t : stages) {
      stage(t, a, b, c, d);
      std::swap(a, c);
      std::swap(b, d);
    }
    if (a != re) {
      std::copy(a, a + n, re);
      std::copy(b, b + n, im);
    }
  }

 private:
  static void stage(const Stage& t, const D8* a, const D8* b, D8* c, D8* d) {
    const int p = t.radix, m = t.left, l = t.done;
    Array<D8> x(p), y(p);
    Array<double> cs(p * p), sn(p * p);
    for (int q = 0; q < p; q++)
      for (int r = 0; r < p; r++) {
        cs[q * p + r] = std::cos(2 * PI * (q * r % p) / p);
        sn[q * p + r] = -std::sin(2 * PI * (q * r % p) / p);
      }
    for (int j = 0; j < l; j++) {
      const double *wc = &t.c[j * p], *ws = &t.s[j * p];
      for (int k = 0; k < m; k++) {
        const D8 *ar = a + k + m * p * j, *br = b + k + m * p * j;
        D8 *cr = c + k + m * j, *dr = d + k + m * j;
        const int out = m * l;
        if (p == 4) {
          D8 x0 = ar[0], y0 = br[0];
          D8 x1 = ar[m] * wc[1] - br[m] * ws[1], y1 = ar[m] * ws[1] + br[m] * wc[1];
          D8 x2 = ar[2 * m] * wc[2] - br[2 * m] * ws[2], y2 = ar[2 * m] * ws[2] + br[2 * m] * wc[2];
          D8 x3 = ar[3 * m] * wc[3] - br[3 * m] * ws[3], y3 = ar[3 * m] * ws[3] + br[3 * m] * wc[3];
          D8 s0 = x0 + x2, s1 = x0 - x2, s2 = x1 + x3, s3 = x1 - x3;
          D8 t0 = y0 + y2, t1 = y0 - y2, t2 = y1 + y3, t3 = y1 - y3;
          cr[0] = s0 + s2; dr[0] = t0 + t2;
          cr[out] = s1 + t3; dr[out] = t1 - s3;
          cr[2 * out] = s0 - s2; dr[2 * out] = t0 - t2;
          cr[3 * out] = s1 - t3; dr[3 * out] = t1 + s3;
          continue;
        }
        for (int r = 0; r < p; r++) {
          x[r] = ar[m * r] * wc[r] - br[m * r] * ws[r];
          y[r] = ar[m * r] * ws[r] + br[m * r] * wc[r];
        }
        for (int q = 0; q < p; q++) {
          D8 u = x[0], v = y[0];
          for (int r = 1; r < p; r++) {
            const double e = cs[q * p + r], f = sn[q * p + r];
            u += x[r] * e - y[r] * f;
            v += x[r] * f + y[r] * e;
          }
          cr[out * q] = u;
          dr[out * q] = v;
        }
      }
    }
  }
};

// ---------------------------------------------------------------- blur on the sphere
constexpr int BLOCK = 4;  // vectors of eight rows that go through the recurrence together

// What depends on the height only. half = h / 2 rows of one hemisphere; the other follows by symmetry.
struct Tables {
  int h, half, padded;     // padded: half, rounded up to whole blocks
  Fourier fourier;
  Array<D8> x, logsin;     // cosine of the colatitude and log2 of its sine
  // Row values to values that integrate exactly against harmonics. [odd order][odd across the equator], half x half.
  Array<double> weigh[2][2];
  Array<double> start;     // log2 of the first harmonic of each order without its sine

  Tables(int h, Pool& pool) : h(h), half(h / 2), padded((half + 8 * BLOCK - 1) / (8 * BLOCK) * 8 * BLOCK), fourier(2 * h) {
    x.assign(padded / 8, D8{});
    logsin.assign(padded / 8, all(-1e6));
    for (int i = 0; i < half; i++) {
      double a = (i + .5) * PI / h;
      x[i / 8][i % 8] = std::cos(a);
      logsin[i / 8][i % 8] = std::log2(std::sin(a));
    }
    double g = -.5 * std::log2(4 * PI);
    for (int m = 0; m < h; m++) {
      if (m) g += .5 * std::log2(1 - .5 / m);
      start.push_back(g + .5 * std::log2(2. * m + 1));
    }
    quadrature(pool);
  }

 private:
  // The trigonometric interpolant of a column is integrated on twice as many rows with Fejer's weights.
  void quadrature(Pool& pool) {
    const int fine = 2 * h;
    Array<double> w(fine);
    pool.each(fine, [&](int j) {
      double b = (j + .5) * PI / fine, s = 0;
      for (int k = 1; k < h; k++) s += std::cos(2 * k * b) / (4. * k * k - 1);
      w[j] = (1 - 2 * s) / h * 2 * PI;
    });
    for (int odd = 0; odd < 2; odd++) {
      // kernel[q]: sum of the basis functions at the angle (q + 1/2) pi / fine
      Array<double> kernel(4 * h);
      pool.each(4 * h, [&](int q) {
        double a = (q + .5) * PI / fine, s = odd ? .5 * std::cos(h * a) : .5;
        for (int k = 1; k < h; k++) s += std::cos(k * a);
        kernel[q] = s / h;
      });
      auto at = [&](int q) { return kernel[q < 0 ? -q - 1 : q]; };
      Array<double> spread(size_t(fine) * h), weighted(size_t(fine) * h);
      for (int y = 0; y < h; y++)
        for (int j = 0; j < fine; j++) {
          double t = at(j - 2 * y - 1) + (odd ? -1 : 1) * at(j + 2 * y + 1);
          spread[size_t(y) * fine + j] = t;
          weighted[size_t(y) * fine + j] = t * w[j];
        }
      for (auto& q : weigh[odd]) q.resize(size_t(half) * half);
      pool.each(half, [&](int y) {
        for (int z = 0; z < half; z++) {
          double v[2];
          for (int side = 0; side < 2; side++) {
            const double *p = &weighted[size_t(y) * fine], *q = &spread[size_t(side ? h - 1 - z : z) * fine];
            double s[8] = {};
            for (int j = 0; j + 8 <= fine; j += 8)
              for (int k = 0; k < 8; k++) s[k] += p[j + k] * q[j + k];
            v[side] = 0;
            for (double k : s) v[side] += k;
            for (int j = fine / 8 * 8; j < fine; j++) v[side] += p[j] * q[j];
          }
          weigh[odd][0][size_t(y) * half + z] = v[0] + v[1];
          weigh[odd][1][size_t(y) * half + z] = v[0] - v[1];
        }
      });
    }
  }
};

// Tables of the last two heights
std::shared_ptr<const Tables> tables(int h, Pool& pool) {
  static std::mutex lock;
  static Array<std::shared_ptr<const Tables>> kept;
  std::lock_guard<std::mutex> l(lock);
  for (auto& t : kept)
    if (t->h == h) return t;
  if (kept.size() == 2) kept.erase(kept.begin());
  kept.push_back(std::make_shared<Tables>(h, pool));
  return kept.back();
}

// Normalized Legendre functions of order m for one block of rows, degree by degree. a(l) and b(l) are the factors of
// P(l) = a(l) x P(l-1) - b(l) P(l-2). use(l - m, values) sees the first n degrees. Values far below rounding are carried with
// a separate power of two, because they would underflow and later matter.
template <class Use>
inline void harmonics(const Tables& t, int m, int n, int block, const double* a, const double* b, Use use) {
  constexpr double BIG = 0x1p250, DOWN = 0x1p-500;
  const D8* x = &t.x[block * BLOCK];
  D8 p[BLOCK], q[BLOCK] = {}, power[BLOCK], seen[BLOCK];
  bool alive = true;
  for (int i = 0; i < BLOCK; i++)
    for (int k = 0; k < 8; k++) {
      double g = t.start[m] + m * t.logsin[block * BLOCK + i][k];
      double s = g < -250 ? std::floor((g + 250) / 500) : 0;
      if (s < -1e4) { s = 0; g = -1e9; }  // beyond the last row
      power[i][k] = s;
      p[i][k] = std::exp2(g - 500 * s);
      alive &= s == 0;
    }
  int j = 0;
  for (; j < n && !alive; j++) {
    alive = true;
    for (int i = 0; i < BLOCK; i++) {
      if (j) {
        D8 r = a[j] * x[i] * p[i] - b[j] * q[i];
        q[i] = p[i];
        p[i] = r;
      }
      I8 large = (p[i] > BIG) | (p[i] < -BIG);
      large &= power[i] < 0;
      p[i] = where(large, p[i] * DOWN, p[i]);
      q[i] = where(large, q[i] * DOWN, q[i]);
      power[i] = where(large, power[i] + 1, power[i]);
      I8 here = power[i] == 0;
      seen[i] = where(here, p[i], D8{});
      for (int k = 0; k < 8; k++) alive &= here[k] != 0;
    }
    use(j, seen);
  }
  for (; j < n; j++) {
    if (j)
      for (int i = 0; i < BLOCK; i++) {
        D8 r = a[j] * x[i] * p[i] - b[j] * q[i];
        q[i] = p[i];
        p[i] = r;
      }
    use(j, p);
  }
}

// blurred: one h x 2h picture for each sigma (equatorial pixels)
void blur(const uint8_t* image, const Tables& t, const Array<double>& sigmas, Array<Buffer<float>>& blurred, Pool& pool) {
  const int h = t.h, w = 2 * h, half = t.half, count = int(sigmas.size());
  const int lanes = (half + 7) / 8, blocks = t.padded / (8 * BLOCK);
  // Fourier coefficients of north plus south and north minus south: [side][row][order], real and imaginary part
  Buffer<double> spectrum(size_t(4) * half * h), weighed(size_t(4) * t.padded * h);
  auto at = [&](int side, int y) { return &spectrum[(size_t(side) * half + y) * 2 * h]; };
  pool.each(lanes, [&](int g) {
    Array<D8> buffer(4 * w);
    D8 *re = &buffer[0], *im = re + w;
    const int n = std::min(8, half - 8 * g);
    for (int k = 0; k < n; k++) {
      const uint8_t *north = image + size_t(8 * g + k) * w, *south = image + size_t(h - 1 - 8 * g - k) * w;
      double *a = (double*)re + k, *b = (double*)im + k;
      for (int i = 0; i < w; i++) {
        a[8 * i] = north[i];
        b[8 * i] = south[i];
      }
    }
    t.fourier.run(re, im, im + w, im + 2 * w);
    for (int k = 0; k < n; k++) {
      double *sum = at(0, 8 * g + k), *difference = at(1, 8 * g + k);
      for (int m = 0; m < h; m++) {
        const int o = m ? w - m : 0;
        double a = re[m][k], b = im[m][k], c = re[o][k], d = im[o][k], f = .5 / w;
        double nr = (a + c) * f, ni = (b - d) * f, sr = (b + d) * f, si = (c - a) * f;
        sum[2 * m] = nr + sr; sum[2 * m + 1] = ni + si;
        difference[2 * m] = nr - sr; difference[2 * m + 1] = ni - si;
      }
    }
  });
  // Quadrature. Result: [order][side][part][row]
  constexpr int WIDE = 16;  // orders at a time, all even or all odd
  pool.each(2 * ((h + 2 * WIDE - 1) / (2 * WIDE)), [&](int task) {
    const int odd = task & 1, first = (task >> 1) * 2 * WIDE + odd;
    Array<D8> packed(size_t(half) * WIDE / 4);
    for (int side = 0; side < 2; side++) {
      double* in = (double*)packed.data();
      for (int y = 0; y < half; y++)
        for (int k = 0; k < WIDE; k++) {
          const int m = first + 2 * k;
          in[(y * WIDE + k) * 2] = m < h ? at(side, y)[2 * m] : 0;
          in[(y * WIDE + k) * 2 + 1] = m < h ? at(side, y)[2 * m + 1] : 0;
        }
      for (int m = first; m < std::min(h, first + 2 * WIDE); m += 2)
        for (int part = 0; part < 2; part++) {
          double* rest = &weighed[(size_t(4) * m + 2 * side + part) * t.padded];
          std::fill(rest + half, rest + t.padded, 0.);
        }
      const double* g = t.weigh[odd][side].data();
      for (int y = 0; y < half; y++, g += half) {
        D8 s0{}, s1{}, s2{}, s3{};
        const D8* v = packed.data();
        for (int z = 0; z < half; z++, v += 4) {
          const D8 f = all(g[z]);
          s0 += f * v[0]; s1 += f * v[1]; s2 += f * v[2]; s3 += f * v[3];
        }
        const D8 s[4] = {s0, s1, s2, s3};
        for (int k = 0; k < WIDE; k++) {
          const int m = first + 2 * k;
          if (m >= h) break;
          for (int part = 0; part < 2; part++) weighed[(size_t(4) * m + 2 * side + part) * t.padded + y] = s[k / 4][2 * (k % 4) + part];
        }
      }
    }
  });
  // Pictures from the least to the most blurred. Degrees that the blur reduces below 1e-9 are left out: used[k] remain.
  Array<int> sorted(count), used(count);
  std::iota(sorted.begin(), sorted.end(), 0);
  std::sort(sorted.begin(), sorted.end(), [&](int p, int q) { return sigmas[p] < sigmas[q]; });
  Array<Array<double>> fade(count, Array<double>(h));
  for (int k = 0; k < count; k++)
    for (int l = 0; l < h; l++) {
      const double f = std::exp(-.5 * l * (l + 1.) * std::pow(sigmas[sorted[k]] * PI / h, 2));
      if (f > 1e-9) used[k] = l + 1;
      fade[k][l] = f;
    }
  // [picture][eight rows][order][north real, north imaginary, south real, south imaginary]
  Buffer<D8> back(size_t(count) * lanes * h * 4);
  pool.each(h, [&](int task) {
    const int m = task & 1 ? h - 1 - task / 2 : task / 2;  // long and short orders alternate
    const int n = std::max(0, used[0] - m);
    Array<double> a(n), b(n), c(2 * n);
    for (int j = 1; j < n; j++) {
      const double l = m + j;
      a[j] = std::sqrt((4 * l * l - 1) / ((l - m) * (l + m)));
      b[j] = j > 1 ? a[j] / a[j - 1] : 0;
    }
    // near a pole harmonics of high order vanish
    auto empty = [&](int block) {
      const int last = std::min(half - 1, (block + 1) * 8 * BLOCK - 1);
      return m > h * std::sin((last + .5) * PI / h) + std::max(100., .01 * h);
    };
    for (int block = 0; block < blocks; block++) {
      if (empty(block)) continue;
      const D8 *g[2][2];
      Array<D8> local(4 * BLOCK);
      for (int side = 0; side < 2; side++)
        for (int part = 0; part < 2; part++) {
          D8* to = &local[(2 * side + part) * BLOCK];
          std::memcpy((void*)to, &weighed[(size_t(4) * m + 2 * side + part) * t.padded + block * 8 * BLOCK], 64 * BLOCK);
          g[side][part] = to;
        }
      harmonics(t, m, n, block, a.data(), b.data(), [&](int j, const D8* p) {
        const D8 *re = g[j & 1][0], *im = g[j & 1][1];
        D8 u{}, v{};
        for (int i = 0; i < BLOCK; i++) { u += p[i] * re[i]; v += p[i] * im[i]; }
        c[2 * j] += sum(u);
        c[2 * j + 1] += sum(v);
      });
    }
    constexpr int MOST = 8;  // pictures per pass
    for (int from = 0; from < count; from += MOST) {
      const int some = std::min(MOST, count - from), degrees = std::max(0, used[from] - m);
      Array<double> scaled(size_t(degrees) * 2 * MOST);
      Array<int> active(degrees);
      for (int j = 0; j < degrees; j++)
        for (int k = 0; k < some && m + j < used[from + k]; k++) {
          active[j] = k + 1;
          for (int part = 0; part < 2; part++) scaled[(j * MOST + k) * 2 + part] = c[2 * j + part] * fade[from + k][m + j];
        }
      for (int block = 0; block < blocks; block++) {
        D8 s[2][2 * MOST][BLOCK] = {};
        if (degrees && !empty(block))
          harmonics(t, m, degrees, block, a.data(), b.data(), [&](int j, const D8* p) {
            const double* f = &scaled[j * 2 * MOST];
            auto& to = s[j & 1];
            auto add = [&](auto fixed) {
              for (int k = 0; k < 2 * decltype(fixed)::value; k++)
                for (int i = 0; i < BLOCK; i++) to[k][i] += p[i] * f[k];
            };
            switch (active[j]) {
              case 1: return add(std::integral_constant<int, 1>{});
              case 2: return add(std::integral_constant<int, 2>{});
              case 3: return add(std::integral_constant<int, 3>{});
              case 4: return add(std::integral_constant<int, 4>{});
              case 5: return add(std::integral_constant<int, 5>{});
              case 6: return add(std::integral_constant<int, 6>{});
              case 7: return add(std::integral_constant<int, 7>{});
              default: return add(std::integral_constant<int, 8>{});
            }
          });
        for (int k = 0; k < some; k++)
          for (int i = 0; i < BLOCK && block * BLOCK + i < lanes; i++) {
            D8* to = &back[((size_t(from + k) * lanes + block * BLOCK + i) * h + m) * 4];
            for (int part = 0; part < 2; part++) {
              to[part] = s[0][2 * k + part][i] + s[1][2 * k + part][i];
              to[2 + part] = s[0][2 * k + part][i] - s[1][2 * k + part][i];
            }
          }
      }
    }
  });
  for (int b = 0; b < count; b++) blurred.emplace_back(size_t(h) * w);
  pool.each(count * lanes, [&](int task) {
    const int rank = task / lanes, b = sorted[rank], g = task % lanes, n = std::min(8, half - 8 * g);
    Array<D8> buffer(4 * w, D8{});
    D8 *re = &buffer[0], *im = re + w;
    const D8* v = &back[(size_t(rank) * lanes + g) * h * 4];
    for (int m = 0; m < h; m++, v += 4) {
      re[m] = v[0] - v[3];
      im[m] = v[1] + v[2];
      if (m) {
        re[w - m] = v[0] + v[3];
        im[w - m] = v[2] - v[1];
      }
    }
    t.fourier.run(im, re, im + w, im + 2 * w);  // swapped: the inverse
    for (int k = 0; k < n; k++) {
      float *north = &blurred[b][size_t(8 * g + k) * w], *south = &blurred[b][size_t(h - 1 - 8 * g - k) * w];
      const double *u = (double*)re + k, *v = (double*)im + k;
      for (int i = 0; i < w; i++) { north[i] = float(u[8 * i]); south[i] = float(v[8 * i]); }
    }
  });
}

// ---------------------------------------------------------------- points
struct Vec {
  double x, y, z;
  Vec operator*(double s) const { return {x * s, y * s, z * s}; }
  Vec operator+(Vec q) const { return {x + q.x, y + q.y, z + q.z}; }
  double dot(Vec q) const { return x * q.x + y * q.y + z * q.z; }
};
struct Point { float x, y; double size, strength; };

inline Vec ray(double x, double y, int w) {
  const double lon = (x + .5) * (2 * PI / w) - PI, lat = (y + .5) * (2 * PI / w) - PI / 2;
  return {std::sin(lon) * std::cos(lat), std::sin(lat), std::cos(lon) * std::cos(lat)};
}
// Row and column of a picture with a border: a row beyond a pole continues half a turn away.
inline size_t wrapped(int x, int y, int h) {
  const int w = 2 * h;
  if (y < 0) { y = -1 - y; x += h; }
  if (y >= h) { y = 2 * h - 1 - y; x += h; }
  return size_t(y) * w + (x + w) % w;
}

// Cubic spline coefficients with mirror ends along n vectors, stride apart
inline void prefilter(D8* a, int n, int stride) {
  constexpr double z = -0.267949192431122706472553658494127633, gain = (1. - z) * (1. - 1. / z);
  D8 first = a[0] * gain;
  double power = z;
  for (int i = 1; i < n && i < 40; i++, power *= z) first += a[i * stride] * (power * gain);
  D8 previous = a[0] = first;
  for (int i = 1; i < n; i++) previous = a[i * stride] = a[i * stride] * gain + z * previous;
  previous = a[(n - 1) * stride] = (z * a[(n - 2) * stride] + previous) * (z / (z * z - 1.));
  for (int i = n - 2; i >= 0; i--) previous = a[i * stride] = z * (previous - a[i * stride]);
}

inline void cubic_weights(double t, double* a) {
  const double u = 1 - t;
  a[0] = u * u * u / 6;
  a[1] = (t * t * (t - 2) * 3 + 4) / 6;
  a[2] = (u * u * (u - 2) * 3 + 4) / 6;
  a[3] = 1. - a[0] - a[1] - a[2];
}
inline double sinc(double t) { return t == 0 ? 1 : std::sin(t) / t; }

// Three Newton steps on nine samples in equal angular steps. False if the point is an edge or does not settle.
bool refine(const double* spline, int stride, int h, Vec& p, double& response) {
  const double unit = PI / h, scale = h / PI, step = .7;
  const double ca[3] = {1, std::cos(unit * step), std::cos(std::sqrt(2.) * unit * step)};
  const double sa[3] = {1, sinc(unit * step), sinc(std::sqrt(2.) * unit * step)};
  const Vec seed = p;
  for (int round = 0; round < 3; round++) {
    const double length = std::max(1e-15, std::sqrt(p.z * p.z + p.x * p.x));
    const Vec e{p.z / length, 0, -p.x / length};
    const Vec n{p.y * e.z, p.z * e.x - p.x * e.z, -p.y * e.x};
    double d[3][3];
    for (int v = -1; v <= 1; v++)
      for (int u = -1; u <= 1; u++) {
        const int j = u * u + v * v;
        const Vec q = p * ca[j] + (e * u + n * v) * (unit * step * sa[j]);
        // The position is rounded to single precision, then shifted into the border of five pixels, as in core.py.
        const float x = float(std::atan2(q.x, q.z) * scale + (h + 1.5)) + 3.f;
        const float y = float(std::atan2(q.y, std::sqrt(q.x * q.x + q.z * q.z)) * scale + (h * .5 + 1.5)) + 3.f;
        const int i = int(x), k = int(y);
        double wx[4], wy[4], s = 0;
        cubic_weights(double(x) - i, wx);
        cubic_weights(double(y) - k, wy);
        for (int r = 0; r < 4; r++) {
          const double* a = spline + size_t(k - 1 + r) * stride + i - 1;
          s += wy[r] * (a[0] * wx[0] + a[1] * wx[1] + a[2] * wx[2] + a[3] * wx[3]);
        }
        d[v + 1][u + 1] = s;
      }
    const double c = d[1][1], gx = (d[1][2] - d[1][0]) * .5, gy = (d[2][1] - d[0][1]) * .5;
    const double xx = d[1][2] + d[1][0] - 2 * c, yy = d[2][1] + d[0][1] - 2 * c;
    const double xy = (d[2][2] + d[0][0] - d[0][2] - d[2][0]) * .25;
    const double det = xx * yy - xy * xy, inverse = det == 0 ? 0 : step / det;
    const double dx = (xy * gy - yy * gx) * inverse, dy = (xy * gx - xx * gy) * inverse;
    const double t = std::sqrt(dx * dx + dy * dy) * unit;
    if (!std::isfinite(t)) return false;
    p = p * std::cos(t) + (e * dx + n * dy) * (unit * sinc(t));
    if (round == 2) {
      const Vec moved = p + seed * -1;
      response = std::fabs(c);
      return det > (xx + yy) * (xx + yy) / 12.1 && xx * c < 0 && t < .25 * unit && std::sqrt(moved.dot(moved)) < 3 * unit;
    }
  }
  return false;
}

// Points on the unit sphere in small cubes, to find neighbors
class Cells {
 public:
  Cells(double reach, int n) : cells(std::min(128., .5 / reach)), head(65536, -1), link(n), v(n) {}
  void add(int i, Vec p) {
    v[i] = p;
    int b = bucket(index(p.x), index(p.y), index(p.z));
    link[i] = head[b];
    head[b] = i;
  }
  // Whether near(j, squared distance) holds for a stored point within reach
  template <class Near> bool any(Vec p, double reach, Near near) const {
    const double r = reach + 1e-12;
    for (int x = index(p.x - r); x <= index(p.x + r); x++)
      for (int y = index(p.y - r); y <= index(p.y + r); y++)
        for (int z = index(p.z - r); z <= index(p.z + r); z++)
          for (int j = head[bucket(x, y, z)]; j >= 0; j = link[j]) {
            const Vec d = v[j] + p * -1;
            if (near(j, d.dot(d))) return true;
          }
    return false;
  }

 private:
  int index(double a) const { return int((a + 2) * cells); }
  static int bucket(int x, int y, int z) {
    return int((((uint32_t(x) << 18) + (uint32_t(y) << 9) + uint32_t(z)) * 2654435761u) >> 16);
  }
  double cells;
  Array<int> head, link;
  Array<Vec> v;
};

// The strongest points of one size, at most budget, strongest first
Array<Point> find(const Buffer<float>& wide, const Buffer<float>& narrow, double size, int h, int budget, const uint8_t* mask, Pool& pool) {
  const int w = 2 * h, rows = h + 10, columns = w + 10, stride = (columns + 7) / 8 * 8;
  const double contrast = std::log(std::cbrt(2.));
  Buffer<D8> storage(size_t(rows) * stride / 8);
  double* a = (double*)storage.get();
  pool.each(rows, [&](int r) {
    int y = r - 5, turn = 0;
    if (y < 0) { y = -1 - y; turn = h; }
    if (y >= h) { y = 2 * h - 1 - y; turn = h; }
    double* to = a + size_t(r) * stride;
    const float *p = &wide[size_t(y) * w], *q = &narrow[size_t(y) * w];
    auto copy = [&](int from, int n, double* out) {
      for (int i = 0; i < n; i++) out[i] = double(p[from + i] - q[from + i]) / contrast;
    };
    copy(turn, w - turn, to + 5);
    copy(0, turn, to + 5 + w - turn);
    for (int i = 0; i < 5; i++) { to[i] = to[w + i]; to[w + 5 + i] = to[5 + i]; }
    for (int i = columns; i < stride; i++) to[i] = 0;
  });
  // Seeds: maxima above 1 and minima below -1 in 3 x 3 pixels. Ties count.
  Array<Array<int>> seeds(h);
  pool.each(h, [&](int y) {
    const double* c = a + size_t(y + 5) * stride + 5;
    Array<uint8_t> flag(w);
    uint8_t* f = flag.data();
    for (int i = 0; i < w; i++) {
      const double *p = c + i, *u = p - stride, *d = p + stride, v = *p;
      const double high = std::max(std::max(std::max(u[-1], u[0]), std::max(u[1], p[-1])), std::max(std::max(p[1], d[-1]), std::max(d[0], d[1])));
      const double low = std::min(std::min(std::min(u[-1], u[0]), std::min(u[1], p[-1])), std::min(std::min(p[1], d[-1]), std::min(d[0], d[1])));
      f[i] = ((v >= high) & (v > 1)) | ((v <= low) & (v < -1));
    }
    for (int i = 0; i < w; i++)
      if (f[i]) seeds[y].push_back(i);
  });
  pool.each(stride / 8, [&](int i) { prefilter(storage.get() + i, rows, stride / 8); });
  pool.each((rows + 7) / 8, [&](int g) {
    Array<D8> line(columns);
    double* l = (double*)line.data();
    const int n = std::min(8, rows - 8 * g);
    for (int k = 0; k < n; k++)
      for (int i = 0; i < columns; i++) l[8 * i + k] = a[size_t(8 * g + k) * stride + i];
    prefilter(line.data(), columns, 1);
    for (int k = 0; k < n; k++)
      for (int i = 0; i < columns; i++) a[size_t(8 * g + k) * stride + i] = l[8 * i + k];
  });
  struct Found { Vec p; double strength; };
  Array<Array<Found>> by_row(h);
  pool.each(h, [&](int y) {
    for (int x : seeds[y]) {
      Found f{ray(x, y, w), 0};
      if (refine(a, stride, h, f.p, f.strength)) by_row[y].push_back(f);
    }
  });
  Array<Found> found;
  for (auto& r : by_row) found.insert(found.end(), r.begin(), r.end());
  std::stable_sort(found.begin(), found.end(), [](const Found& p, const Found& q) { return p.strength > q.strength; });
  // Within half a pixel only the strongest stays. A point that was dropped still drops weaker ones.
  const double reach = .5 * PI / h, scale = w / (2 * PI);
  Cells cells(reach, int(found.size()));
  Array<Point> out;
  for (int i = 0; i < int(found.size()) && int(out.size()) < budget; i++) {
    const Vec p = found[i].p;
    const bool close = cells.any(p, reach, [&](int, double d) { return d <= reach * reach; });
    cells.add(i, p);
    if (close) continue;
    const float x = float(std::atan2(p.x, p.z) * scale + (h + 1.5)) - 2;
    const float y = float(std::atan2(p.y, std::sqrt(p.x * p.x + p.z * p.z)) * scale + (h * .5 + 1.5)) - 2;
    if (mask) {
      const int column = (int(std::floor(x + .5)) + w) % w, row = std::clamp(int(std::floor(y + .5)), 0, h - 1);
      if (!mask[size_t(row) * w + column]) continue;
    }
    out.push_back({x, y, size, found[i].strength});
  }
  return out;
}

// Where two sizes found the same spot, keep the stronger point: within half the smaller size, at least a pixel
Array<Point> merge(Array<Point> points, int h, int budget) {
  std::stable_sort(points.begin(), points.end(), [](const Point& p, const Point& q) { return p.strength > q.strength; });
  double largest = 0;
  for (auto& p : points) largest = std::max(largest, p.size);
  const double unit = PI / h, reach = std::max(1., .5 * largest) * unit;
  Cells cells(reach, int(points.size()));
  Array<Point> out;
  for (int i = 0; i < int(points.size()) && int(out.size()) < budget; i++) {
    const Point p = points[i];
    const Vec v = ray(p.x, p.y, 2 * h);
    const bool close = cells.any(v, reach, [&](int j, double d) {
      const double limit = std::max(1., .5 * std::min(p.size, points[j].size)) * unit;
      return points[j].size != p.size && std::sqrt(d) < limit;
    });
    if (close) continue;
    cells.add(i, v);
    out.push_back(p);
  }
  return out;
}

// ---------------------------------------------------------------- descriptors
struct Pixel { float v[4]; };
typedef float F4 __attribute__((vector_size(16)));

// Gradient of every pixel as a vector in space, with a border of two pixels
void gradients(const Buffer<float>& image, int h, const Buffer<Pixel>& field, Pool& pool) {
  const int w = 2 * h, stride = w + 4;
  Array<double> sine(w), cosine(w);
  for (int x = 0; x < w; x++) {
    const double lon = (x + .5) * PI / h - PI;
    sine[x] = std::sin(lon);
    cosine[x] = std::cos(lon);
  }
  pool.each(h, [&](int y) {
    const double lat = (y + .5) * PI / h - PI / 2, s = std::sin(lat), c = std::cos(lat);
    const float* here = &image[size_t(y) * w];
    Pixel* out = &field[size_t(y + 2) * stride + 2];
    auto put = [&](int x, float left, float right, float up, float down) {
      const double gx = (right - left) * .5f / c, gy = (down - up) * .5f;
      out[x] = {{float(gx * cosine[x] - gy * s * sine[x]), float(gy * c), float(-gx * sine[x] - gy * s * cosine[x]), 0}};
    };
    const bool inside = y > 0 && y < h - 1;
    if (inside)
      for (int x = 1; x < w - 1; x++) put(x, here[x - 1], here[x + 1], here[x - w], here[x + w]);
    for (int x = 0; x < w; x += inside ? w - 1 : 1)
      put(x, image[wrapped(x - 1, y, h)], image[wrapped(x + 1, y, h)], image[wrapped(x, y - 1, h)], image[wrapped(x, y + 1, h)]);
  });
  for (int y = -2; y < h + 2; y++)
    for (int x = -2; x < w + 2; x += y >= 0 && y < h && x == -1 ? w + 1 : 1)
      if (y < 0 || y >= h || x < 0 || x >= w) {
        const size_t from = wrapped(x, y, h);
        field[size_t(y + 2) * stride + x + 2] = field[(from / w + 2) * stride + from % w + 2];
      }
}

// Polynomial with a largest error of 6e-9 radians before rounding
inline F16 arctangent(F16 y, F16 x) {
  const I16 sign = I16{} + INT32_MIN;
  const F16 ax = (F16)((I16)x & ~sign), ay = (F16)((I16)y & ~sign);
  const I16 steep = ay > ax;
  const F16 high = where(steep, ay, ax), low = where(steep, ax, ay);
  const F16 t = low / where(high > 0, high, allf(1)), s = t * t;
  F16 p = allf(2.4567190320e-03f);
  for (float c : {-1.4401335406e-02f, 3.9781186071e-02f, -7.2348540607e-02f, 1.0498944418e-01f, -1.4161228722e-01f, 1.9985906695e-01f,
                  -3.3332597023e-01f, 9.9999988638e-01f}) p = p * s + c;
  p *= t;
  p = where(steep, float(PI / 2) - p, p);
  p = where(x < 0, float(PI) - p, p);
  return (F16)((I16)p | ((I16)y & sign));
}

// A square grid around a point, in units of the size, and what depends on its angular radius only
template <int SIDE> struct Grid {
  static constexpr int N = SIDE * SIDE, VECTORS = (N + 15) / 16;
  F16 x[VECTORS] = {}, y[VECTORS] = {}, cosine[VECTORS] = {}, along_x[VECTORS] = {}, along_y[VECTORS] = {}, weight[VECTORS] = {};
  Grid(double spacing, double spread, double angle) {
    for (int i = 0; i < N; i++) {
      const double u = (i % SIDE - (SIDE - 1) * .5) * spacing, v = (i / SIDE - (SIDE - 1) * .5) * spacing;
      const double r = std::sqrt(u * u + v * v) * angle;
      const int a = i / 16, b = i % 16;
      x[a][b] = float(u); y[a][b] = float(v);
      cosine[a][b] = float(std::cos(r));
      along_x[a][b] = float(u * angle * sinc(r));
      along_y[a][b] = float(v * angle * sinc(r));
      weight[a][b] = float(std::exp(-(u * u + v * v) / (2 * spread * spread)));
    }
  }
};

// Weighted gradients on the grid, carried back to the center p along great circles, in the axes e and n
template <int SIDE>
void sample(const Grid<SIDE>& grid, const Buffer<Pixel>& field, int h, const float* p, const float* e, const float* n, F16* right, F16* down) {
  const int w = 2 * h, stride = w + 4;
  const float scale = float(w / (2 * PI));
  for (int i = 0; i < Grid<SIDE>::VECTORS; i++) {
    F16 q[3], g[3] = {};
    for (int k = 0; k < 3; k++) q[k] = p[k] * grid.cosine[i] + e[k] * grid.along_x[i] + n[k] * grid.along_y[i];
    F16 level = q[0] * q[0] + q[2] * q[2];
    for (int k = 0; k < 16; k++) level[k] = std::sqrt(level[k]);
    // Positions are rounded to 1/32 pixel, as OpenCV does for core.py
    const F16 u = (arctangent(q[0], q[2]) * scale + (h + 1.5f)) * 32 + .5f, v = (arctangent(q[1], level) * scale + (h * .5f + 1.5f)) * 32 + .5f;
    const int used = std::min(16, SIDE * SIDE - 16 * i);
    for (int k = 0; k < used; k++) {
      const int a = int(u[k]), b = int(v[k]);
      const float s = (a & 31) * (1 / 32.f), t = (b & 31) * (1 / 32.f);
      const Pixel* f = &field[size_t(b >> 5) * stride + (a >> 5)];
      F4 c[4];
      std::memcpy(&c[0], f, 32);
      std::memcpy(&c[2], f + stride, 32);
      const F4 r = c[0] * ((1 - s) * (1 - t)) + c[1] * (s * (1 - t)) + c[2] * ((1 - s) * t) + c[3] * (s * t);
      g[0][k] = r[0]; g[1][k] = r[1]; g[2][k] = r[2];
    }
    const F16 gq = g[0] * q[0] + g[1] * q[1] + g[2] * q[2];
    for (int k = 0; k < 3; k++) g[k] -= gq * q[k];
    const F16 gp = (g[0] * p[0] + g[1] * p[1] + g[2] * p[2]) / (1 + q[0] * p[0] + q[1] * p[1] + q[2] * p[2]);
    for (int k = 0; k < 3; k++) g[k] -= gp * (p[k] + q[k]);
    right[i] = (g[0] * e[0] + g[1] * e[1] + g[2] * e[2]) * grid.weight[i];
    down[i] = (g[0] * n[0] + g[1] * n[1] + g[2] * n[2]) * grid.weight[i];
  }
}

struct Describer {
  Grid<19> first;
  Grid<20> second;
  int column[20];
  float part[20];
  Describer(double size, int h) : first(.5, 1.5, size * PI / h), second(.75, 6, size * PI / h) {
    for (int i = 0; i < 20; i++) {
      const float x = (i - 9.5f) * .25f + 1.5f;
      column[i] = int(std::floor(x));
      part[i] = x - column[i];
    }
  }
  void operator()(const Buffer<Pixel>& field, int h, const Point& point, double* angle, float* out) const {
    const Vec v = ray(point.x, point.y, 2 * h);
    const float p[3] = {float(v.x), float(v.y), float(v.z)}, length = std::max(1e-15f, std::sqrt(p[0] * p[0] + p[2] * p[2]));
    float e[3] = {p[2] / length, 0, -p[0] / length};
    float n[3] = {p[1] * e[2], p[2] * e[0] - p[0] * e[2], -p[1] * e[0]};
    F16 right[Grid<20>::VECTORS], down[Grid<20>::VECTORS];
    sample(first, field, h, p, e, n, right, down);
    double x = 0, y = 0;
    for (int i = 0; i < 361; i++) { x += right[i / 16][i % 16]; y += down[i / 16][i % 16]; }
    *angle = std::atan2(y, x);
    const float c = float(std::cos(*angle)), s = float(std::sin(*angle));
    for (int k = 0; k < 3; k++) {
      const float a = c * e[k] + s * n[k];
      n[k] = c * n[k] - s * e[k];
      e[k] = a;
    }
    sample(second, field, h, p, e, n, right, down);
    double bins[128] = {};
    for (int i = 0; i < Grid<20>::VECTORS; i++) {
      F16 size = right[i] * right[i] + down[i] * down[i];
      for (int k = 0; k < 16; k++) size[k] = std::sqrt(size[k]);
      const F16 turn = arctangent(down[i], right[i]) * float(4 / PI) + 8;  // 4 to 12
      for (int k = 0; k < 16; k++) {
        const int j = 16 * i + k, u = j % 20, r = j / 20, a = int(turn[k]);
        const float f = turn[k] - a;
        for (int dy = 0; dy < 2; dy++)
          for (int dx = 0; dx < 2; dx++) {
            const int cx = column[u] + dx, cy = column[r] + dy;
            if (unsigned(cx) >= 4 || unsigned(cy) >= 4) continue;
            const float m = size[k] * (dx ? part[u] : 1 - part[u]) * (dy ? part[r] : 1 - part[r]);
            double* cell = bins + 32 * cy + 8 * cx;
            cell[a & 7] += m * (1 - f);
            cell[(a + 1) & 7] += m * f;
          }
      }
    }
    double square = 0, total = 0;
    for (double b : bins) square += b * b;
    const double most = .2 * std::sqrt(square);
    for (double& b : bins) total += b = std::min(b, most);
    for (int i = 0; i < 128; i++) out[i] = float(std::sqrt(bins[i] / std::max(total, 1e-12)));
  }
};

int extract(const uint8_t* image, int h, int budget, const double* sizes, int count, double relative_blur, const uint8_t* mask, int threads,
            float* xy, double* size, double* angle, double* strength, float* descriptors) {
  Pool pool(threads);
  const auto t = tables(h, pool);
  // Neighboring sizes share blurs
  Array<double> sigmas;
  auto level = [&](double sigma) {
    for (size_t i = 0; i < sigmas.size(); i++)
      if (std::fabs(sigmas[i] - sigma) < 1e-9 * sigma) return int(i);
    sigmas.push_back(sigma);
    return int(sigmas.size()) - 1;
  };
  Array<int> wide, narrow, smooth;
  for (int i = 0; i < count; i++) {
    wide.push_back(level(sizes[i] * std::pow(2., 1 / 6.)));
    narrow.push_back(level(sizes[i] * std::pow(2., -1 / 6.)));
    smooth.push_back(level(sizes[i] * relative_blur));
  }
  Array<Buffer<float>> blurred;
  blur(image, *t, sigmas, blurred, pool);
  Array<Point> points;
  for (int i = 0; i < count; i++) {
    const auto some = find(blurred[wide[i]], blurred[narrow[i]], sizes[i], h, budget, mask, pool);
    points.insert(points.end(), some.begin(), some.end());
  }
  if (count > 1) points = merge(std::move(points), h, budget);
  const int n = int(points.size());
  Buffer<Pixel> field(size_t(h + 4) * (2 * h + 4));
  for (int i = 0; i < count; i++) {
    Array<int> rows;
    for (int k = 0; k < n; k++)
      if (points[k].size == sizes[i]) rows.push_back(k);
    if (rows.empty()) continue;
    gradients(blurred[smooth[i]], h, field, pool);
    const auto describe = std::make_unique<Describer>(sizes[i], h);
    constexpr int CHUNK = 16;
    pool.each((int(rows.size()) + CHUNK - 1) / CHUNK, [&](int g) {
      for (int k = g * CHUNK; k < std::min(int(rows.size()), (g + 1) * CHUNK); k++) {
        const int r = rows[k];
        (*describe)(field, h, points[r], angle + r, descriptors + size_t(128) * r);
      }
    });
  }
  for (int k = 0; k < n; k++) {
    xy[2 * k] = points[k].x;
    xy[2 * k + 1] = points[k].y;
    size[k] = points[k].size;
    strength[k] = points[k].strength;
  }
  return n;
}
}  // namespace

// image: h rows of 2h gray bytes, h even and at least 16. sizes: count distinct scales in equatorial pixels.
// relative_blur: smoothing of the gradients, relative to the size (0.72 in the report). mask: null, or zero hides.
// Outputs have room for budget rows: position (2), size, angle, strength, descriptor (128), strongest first.
// Returns the number of points, -1 for wrong arguments, -2 when memory or threads run out. Safe to call from several threads.
extern "C" int spherical_sift_extract(const uint8_t* image, int h, int budget, const double* sizes, int count, double relative_blur,
                                      const uint8_t* mask, int threads, float* xy, double* size, double* angle, double* strength,
                                      float* descriptors) {
  if (!image || h < 16 || h % 2 || budget < 1 || !sizes || count < 1 || !(relative_blur > 0) || threads < 1) return -1;
  for (int i = 0; i < count; i++)
    if (!(sizes[i] > 0) || !std::isfinite(sizes[i])) return -1;
  try {
    return extract(image, h, budget, sizes, count, relative_blur, mask, threads, xy, size, angle, strength, descriptors);
  } catch (const std::exception&) {
    return -2;
  }
}
