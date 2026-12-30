// CUDA kernels of the spherical extractor: extrema, their refinement, and descriptors.
// PyTorch owns every device array; see cuda.py. Heights are h, widths 2h.
// Build with --fmad=false so results do not depend on contracted products.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>

namespace points {
// Cubic spline prefilter with mirror ends along one line of n values, in double precision.
// The mirrored tail of the first sum is below rounding for every n the package accepts.
__device__ inline void line(double* a, int n, int stride) {
  constexpr double z = -0.267949192431122706472553658494127633;
  constexpr double gain = (1. - z) * (1. - 1. / z);
  double first = a[0] * gain, zn = z;
  for (int i = 1; i < n && i < 600; i++) {
    first += zn * (a[i * stride] * gain);
    zn *= z;
  }
  double prev = a[0] = first;
  for (int i = 1; i < n; i++) {
    double next = a[i * stride] * gain + z * prev;
    a[i * stride] = next;
    prev = next;
  }
  prev = a[(n - 1) * stride] = (z * a[(n - 2) * stride] + prev) * z / (z * z - 1.);
  for (int i = n - 2; i >= 0; i--) {
    prev = z * (prev - a[i * stride]);
    a[i * stride] = prev;
  }
}
// Copy with a border of five pixels. Rows beyond a pole continue half a turn away.
__global__ void pad(const double* input, double* a, int h) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, w = 2 * h;
  if (i >= (h + 10) * (w + 10)) return;
  int x = i % (w + 10) - 5, y = i / (w + 10) - 5;
  if (y < 0) { y = -1 - y; x += h; }
  if (y >= h) { y = 2 * h - 1 - y; x += h; }
  a[i] = input[y * w + (x + w) % w];
}
// Maxima above 1 and minima below -1 in 3 x 3 pixels. Ties count.
__global__ void peaks(const double* a, unsigned char* flags, int h) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, w = 2 * h, stride = w + 10;
  if (i >= h * w) return;
  const double* p = a + (i / w + 5) * stride + i % w + 5;
  double c = *p;
  bool high = c > 1, low = c < -1;
  for (int j = -stride; j <= stride; j += stride) {
    high &= c >= p[j - 1] && c >= p[j] && c >= p[j + 1];
    low &= c <= p[j - 1] && c <= p[j] && c <= p[j + 1];
  }
  flags[i] = high || low;
}
__global__ void columns(double* a, int h) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 2 * h + 10) line(a + i, h + 10, 2 * h + 10);
}
__global__ void rows(double* a, int h) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < h + 10) line(a + (2 * h + 10) * i, 2 * h + 10, 1);
}
constexpr double pi=3.14159265358979323846;
struct Vec {
    double x,y,z;
    __device__ Vec operator*(double s) const {return {x*s,y*s,z*s};}
    __device__ Vec operator+(Vec q) const {return {x+q.x,y+q.y,z+q.z};}
};
__device__ inline void weights(double t, double *a) {
    double u=1-t;
    a[1]=(t*t*(t-2)*3+4)/6;
    a[2]=(u*u*(u-2)*3+4)/6;
    a[0]=u*u*u/6;
    a[3]=1.-a[0]-a[1]-a[2];
}
__device__ inline double cubic(const double *a,int stride,float x,float y){
    const int i=int(x),j=int(y);
    double wx[4],wy[4],sum=0;
    weights(x-i,wx);weights(y-j,wy);
    for(int v=0;v<4;++v)
        for(int u=0;u<4;++u)
            sum+=a[(j-1+v)*stride+i-1+u]*wy[v]*wx[u];
    return sum;
}
__device__ inline double sinc(double t) {
    double s=pi*(t/pi);
    return s==0?1:sin(s)/s;
}
__global__ void refine_points(const double* coeff,int h,const double* orig,const int* ids,int count,double* positions,double* response,unsigned char* keep){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=count)return;
    int source=ids[i];
    const double unit=pi/h,scale=h/pi,step=.7;
    double ca[3],sa[3];
    for(int i=0;i<3;i++){
        double t=sqrt(double(i))*unit*step;
        ca[i]=cos(t);sa[i]=sinc(t);
    }
    
    {
        Vec q={orig[3*source],orig[3*source+1],orig[3*source+2]},p=q;
        keep[i]=0;
        for(int it=0;it<3;++it){
            double len=fmax(1.e-15,sqrt(p.z*p.z+p.x*p.x));
            Vec e={p.z/len,0,-p.x/len};
            Vec n={p.y*e.z,p.z*e.x-p.x*e.z,-p.y*e.x};
            auto at=[&](int u,int v){
                int j=u*u+v*v;
                Vec sample=p*ca[j]+(e*u+n*v)*unit*step*sa[j];
                // The original lookup first rounds the two ERP coordinates,
                // then shifts them three more pixels into the five-pixel halo.
                float x=float(atan2(sample.x,sample.z)*scale+(h+1.5))+3.f;
                float y=float(atan2(sample.y,hypot(sample.x,sample.z))*scale+(h*.5+1.5))+3.f;
                return cubic(coeff,2*h+10,x,y);
            };
            double c=at(0,0),xp=at(1,0),xm=at(-1,0),yp=at(0,1),ym=at(0,-1);
            double gx=(xp-xm)*.5, gy=(yp-ym)*.5;
            double xx=xp+xm-2*c,yy=yp+ym-2*c;
            double xy=(at(1,1)+at(-1,-1)-at(1,-1)-at(-1,1))*.25;
            double det=xx*yy-xy*xy, inv=det==0?0:step/det;
            double dx=(xy*gy-yy*gx)*inv,dy=(xy*gx-xx*gy)*inv;
            double t=hypot(dx,dy)*unit;
            if(!isfinite(t))return;
            p=p*cos(t)+(e*dx+n*dy)*unit*sinc(t);
            if(it==2){
                Vec d=p+q*(-1);
                keep[i]=(det>(xx+yy)*(xx+yy)/12.1 && xx*c<0 && t<.25*unit &&
                         sqrt(d.x*d.x+d.y*d.y+d.z*d.z)<3*unit);
                positions[3*i]=p.x; positions[3*i+1]=p.y; positions[3*i+2]=p.z;
                response[i]=c;
            }
        }
    }
}
}  // namespace points

namespace descriptor {
constexpr float pi = 3.14159265358979323846f;
struct Vec {
  float x, y, z;
  __device__ inline Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
  __device__ inline Vec operator*(float t) const { return {x * t, y * t, z * t}; }
  __device__ inline float dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
};
struct Pair {
  float x, y;
};
struct Basis {
  Vec p, e, n;
  float unit;
  __device__ inline Basis(const float *key, int w) {
    unit = 2 * pi / w;
    float lon = (key[0] + .5f - w * .5f) * unit,
          lat = (key[1] + .5f - w * .25f) * unit;
    float s = sinf(lon), c = cosf(lon), a = sinf(lat), b = cosf(lat);
    p = {s * b, a, c * b};
    e = {c, 0, -s};
    n = {-s * a, b, -c * a};
  }
  __device__ inline void rotate(float x, float y) {
    float norm = sqrtf(x * x + y * y);
    if (norm > 0) {
      float c = x / norm, s = y / norm;
      Vec right = e * c + n * s;
      n = n * c + e * (-s);
      e = right;
    }
  }
  __device__ inline Pair sample(const Vec *field, int w, float x, float y, float sigma) const {
    float r = sqrtf(x * x + y * y) * sigma * unit;
    Vec q = p * cosf(r) +
            (e * x + n * y) * (sigma * unit * (r > 0 ? sinf(r) / r : 1.f));
    // Avoid discontinuities from rounding the interpolation fractions.
    float u = atan2f(q.x, q.z) / unit + w * .5f + 1.5f;
    float v =
        atan2f(q.y, sqrtf(q.x * q.x + q.z * q.z)) / unit + w * .25f + 1.5f;
    int i = int(u), j = int(v), stride = w + 4;
    auto t = field + j * stride + i;
    u -= i;
    v -= j;
    Vec g = (t[0] * (1 - u) + t[1] * u) * (1 - v) +
            (t[stride] * (1 - u) + t[stride + 1] * u) * v;
    g = g + q * (-g.dot(q));
    g = g + (p + q) * (-g.dot(p) / (1 + p.dot(q)));
    return {e.dot(g), n.dot(g)};
  }
  __device__ inline Pair moment(const Vec *field, int w, int i, float sigma) const {
    float x = (i % 19 - 9) * .5f, y = (i / 19 - 9) * .5f;
    Pair g = sample(field, w, x, y, sigma);
    float weight = expf(-(x * x + y * y) / 4.5f);
    return {g.x * weight, g.y * weight};
  }
  __device__ inline void vote(const Vec *field, int w, int i, float sigma, float *h) const {
    float x = (i % 20 - 9.5f) * .75f, y = (i / 20 - 9.5f) * .75f;
    Pair g = sample(field, w, x, y, sigma);
    float weight = sqrtf(g.x * g.x + g.y * g.y) * expf(-(x * x + y * y) / 72.f);
    x = x / 3 + 1.5f;
    y = y / 3 + 1.5f;
    float a = atan2f(g.y, g.x) * (4 / pi);
    int ix = int(floorf(x)), iy = int(floorf(y)), ia = int(floorf(a));
    x -= ix;
    y -= iy;
    a -= ia;
    for (int k = 0; k < 8; ++k) {
      int u = ix + (k & 1), v = iy + ((k >> 1) & 1), b = (ia + (k >> 2)) & 7;
      if (unsigned(u) >= 4 || unsigned(v) >= 4)
        continue;
      int index = v * 32 + u * 8 + b;
      float val = weight * ((k & 1) ? x : 1 - x) * ((k & 2) ? y : 1 - y) *
                  ((k & 4) ? a : 1 - a);
      atomicAdd(h + index, val);
    }
  }
};
__device__ float reduce(float v, float *tmp) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int i = 16; i; i /= 2)
    v += __shfl_down_sync(0xffffffff, v, i);
  if (!lane)
    tmp[warp] = v;
  __syncthreads();
  float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
  __syncthreads();
  return sum;
}
// One block of 128 threads per point: orientation from the vector sum, then the histogram.
__global__ void fused(const Vec *fields, int w, const float *keys,
                      const int *frames, float *out, float *angles) {
  int k = blockIdx.x, t = threadIdx.x;
  const auto f = fields + size_t(frames[k]) * (w + 4) * (w / 2 + 4);
  keys += 3 * k;
  Basis b(keys, w);
  __shared__ float tmp[4], hist[4][128];
  float x = 0, y = 0;
  for (int i = t; i < 361; i += 128) {
    Pair m = b.moment(f, w, i, keys[2]);
    x += m.x;
    y += m.y;
  }
  x = reduce(x, tmp);
  y = reduce(y, tmp);
  if (!t) angles[k] = atan2f(y, x);
  b.rotate(x, y);
  for (int i = 0; i < 4; i++)
    hist[i][t] = 0;
  __syncthreads();
  for (int i = t; i < 400; i += 128)
    b.vote(f, w, i, keys[2], hist[t / 32]);
  __syncthreads();
  float val = hist[0][t] + hist[1][t] + hist[2][t] + hist[3][t];
  val = fminf(val, .2f * sqrtf(reduce(val * val, tmp)));
  out[128 * k + t] = sqrtf(val / fmaxf(reduce(val, tmp), 1e-12f));
}
}  // namespace descriptor

// response (h, 2h) to spline coefficients (h + 10, 2h + 10) and a flag for every extremum
extern "C" int find_peaks(int h, const double* response, double* a, unsigned char* flags, cudaStream_t s) {
  using namespace points;
  int padded = (h + 10) * (2 * h + 10);
  pad<<<(padded + 255) / 256, 256, 0, s>>>(response, a, h);
  peaks<<<(2 * h * h + 255) / 256, 256, 0, s>>>(a, flags, h);
  columns<<<(2 * h + 10 + 31) / 32, 32, 0, s>>>(a, h);
  rows<<<(h + 10 + 31) / 32, 32, 0, s>>>(a, h);
  return int(cudaGetLastError());
}
// ids: seed pixels. rays: direction of every pixel. Output: directions (count, 3), responses, which to keep
extern "C" int place_peaks(int count, int h, const double* a, const double* rays, const int* ids, double* where, double* response, unsigned char* keep, cudaStream_t s) {
  points::refine_points<<<(count + 127) / 128, 128, 0, s>>>(a, h, rays, ids, count, where, response, keep);
  return int(cudaGetLastError());
}
// fields: gradients (images, h + 4, 2h + 4, 3). keys: x, y, size (count, 3). frames: image of each point
extern "C" int describe(int count, int h, const float* fields, const float* keys, const int* frames, float* out, float* angles, cudaStream_t s) {
  descriptor::fused<<<count, 128, 0, s>>>(reinterpret_cast<const descriptor::Vec*>(fields), 2 * h, keys, frames, out, angles);
  return int(cudaGetLastError());
}

// Runs on the host. order: points by falling strength. Keep those without a stronger point within the
// chord distance r. As in the CPU version, a suppressed point still suppresses weaker ones.
extern "C" int suppress(const double* xyz, const int* order, int count, double r, int* selected) {
  auto bucket = [](int x, int y, int z) {
    uint32_t key = (uint32_t(x) << 18) + (uint32_t(y) << 9) + uint32_t(z);
    return int((key * 2654435761u) >> 16);
  };
  const double cells = std::fmin(128., .5 / r);
  std::vector<int> head(65536, -1), link(count);
  int n = 0;
  for (int i = 0; i < count; i++) {
    const double* p = xyz + 3 * order[i];
    int lo[3], hi[3], k[3];
    for (int t = 0; t < 3; t++) {
      double a = 2. + p[t];
      lo[t] = int((a - r - 1e-12) * cells);
      hi[t] = int((a + r + 1e-12) * cells);
      k[t] = int(a * cells);
    }
    bool take = true;
    for (int x = lo[0]; take && x <= hi[0]; ++x)
      for (int y = lo[1]; take && y <= hi[1]; ++y)
        for (int z = lo[2]; take && z <= hi[2]; ++z)
          for (int j = head[bucket(x, y, z)]; j >= 0; j = link[j]) {
            const double* q = xyz + 3 * order[j];
            double a = p[0] - q[0], b = p[1] - q[1], c = p[2] - q[2];
            if (a * a + b * b + c * c <= r * r) { take = false; break; }
          }
    if (take) selected[n++] = order[i];
    int h = bucket(k[0], k[1], k[2]);
    link[i] = head[h];
    head[h] = i;
  }
  return n;
}
