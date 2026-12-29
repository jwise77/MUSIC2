// This file is part of MUSIC2
// A software package to generate ICs for cosmological simulations
//
// Multi-level unitary FFT field representation, Meyer splicing, and exact adjoint
// operators matching MUSIC2's hierarchical white-noise and density pipeline.

#include "genetic_field.hh"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>

#include "math/special.hh"

namespace genetic
{

//! RAII cache of reusable multi-threaded in-place FFTW r2c/c2r plans keyed by (nx, ny, nz)
struct FftPlanCache
{
  struct PlanPair
  {
    fftw_plan_t r2c = nullptr;
    fftw_plan_t c2r = nullptr;
  };

  std::map<std::tuple<size_t, size_t, size_t>, PlanPair> plans;

  void add_shape(size_t nx, size_t ny, size_t nz)
  {
    const auto key = std::make_tuple(nx, ny, nz);
    if (plans.find(key) != plans.end())
      return;

    const size_t nzp = 2 * (nz / 2 + 1);
    std::vector<real_t> dummy(nx * ny * nzp, static_cast<real_t>(0.0));
    complex_t *cdummy = reinterpret_cast<complex_t *>(dummy.data());

#ifdef USE_FFTW_THREADS
    if (CONFIG::FFTW_threads_ok)
      FFTW_API(plan_with_nthreads)(CONFIG::num_threads);
#endif
    PlanPair pair;
    pair.r2c = FFTW_API(plan_dft_r2c_3d)(static_cast<int>(nx), static_cast<int>(ny), static_cast<int>(nz),
                                         dummy.data(), cdummy, FFTW_ESTIMATE | FFTW_UNALIGNED);
    pair.c2r = FFTW_API(plan_dft_c2r_3d)(static_cast<int>(nx), static_cast<int>(ny), static_cast<int>(nz),
                                         cdummy, dummy.data(), FFTW_ESTIMATE | FFTW_UNALIGNED);
#ifdef USE_FFTW_THREADS
    if (CONFIG::FFTW_threads_ok)
      FFTW_API(plan_with_nthreads)(1);
#endif
    plans[key] = pair;
  }

  const PlanPair *find(size_t nx, size_t ny, size_t nz) const noexcept
  {
    auto it = plans.find(std::make_tuple(nx, ny, nz));
    return (it != plans.end()) ? &it->second : nullptr;
  }

  ~FftPlanCache()
  {
    for (auto &kv : plans)
    {
      if (kv.second.r2c != nullptr)
        FFTW_API(destroy_plan)(kv.second.r2c);
      if (kv.second.c2r != nullptr)
        FFTW_API(destroy_plan)(kv.second.c2r);
    }
  }
};

namespace
{

//! Helper: wrap integer coordinate i into [0, n)
inline int wrap_index(int i, int n) noexcept
{
  int r = i % n;
  return (r < 0) ? (r + n) : r;
}

//! Compute unitary forward FFT on a standalone (nx, ny, nz) real buffer with stride nzp = 2*(nz/2+1)
void unitary_r2c(size_t nx, size_t ny, size_t nz, std::vector<real_t> &buf,
                 const FftPlanCache *cache = nullptr)
{
  const size_t nzc = nz / 2 + 1;
  complex_t *cbuf = reinterpret_cast<complex_t *>(buf.data());
  const FftPlanCache::PlanPair *cached = (cache != nullptr) ? cache->find(nx, ny, nz) : nullptr;
  if (cached != nullptr && cached->r2c != nullptr)
  {
    FFTW_API(execute_dft_r2c)(cached->r2c, buf.data(), cbuf);
  }
  else
  {
#ifdef USE_FFTW_THREADS
    if (CONFIG::FFTW_threads_ok)
      FFTW_API(plan_with_nthreads)(CONFIG::num_threads);
#endif
    fftw_plan_t plan = FFTW_API(plan_dft_r2c_3d)(static_cast<int>(nx), static_cast<int>(ny), static_cast<int>(nz),
                                                 buf.data(), cbuf, FFTW_ESTIMATE);
#ifdef USE_FFTW_THREADS
    if (CONFIG::FFTW_threads_ok)
      FFTW_API(plan_with_nthreads)(1);
#endif
    FFTW_API(execute)(plan);
    FFTW_API(destroy_plan)(plan);
  }

  const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(nx) * static_cast<double>(ny) * static_cast<double>(nz));
  const size_t ncomplex = nx * ny * nzc;
#pragma omp parallel for
  for (size_t q = 0; q < ncomplex; ++q)
  {
    RE(cbuf[q]) *= inv_sqrt_n;
    IM(cbuf[q]) *= inv_sqrt_n;
  }
}

//! Compute unitary inverse FFT on a standalone (nx, ny, nz) complex buffer with stride nzp = 2*(nz/2+1)
void unitary_c2r(size_t nx, size_t ny, size_t nz, std::vector<real_t> &buf,
                 const FftPlanCache *cache = nullptr)
{
  const size_t nzp = 2 * (nz / 2 + 1);
  complex_t *cbuf = reinterpret_cast<complex_t *>(buf.data());
  const FftPlanCache::PlanPair *cached = (cache != nullptr) ? cache->find(nx, ny, nz) : nullptr;
  if (cached != nullptr && cached->c2r != nullptr)
  {
    FFTW_API(execute_dft_c2r)(cached->c2r, cbuf, buf.data());
  }
  else
  {
#ifdef USE_FFTW_THREADS
    if (CONFIG::FFTW_threads_ok)
      FFTW_API(plan_with_nthreads)(CONFIG::num_threads);
#endif
    fftw_plan_t plan = FFTW_API(plan_dft_c2r_3d)(static_cast<int>(nx), static_cast<int>(ny), static_cast<int>(nz),
                                                 cbuf, buf.data(), FFTW_ESTIMATE);
#ifdef USE_FFTW_THREADS
    if (CONFIG::FFTW_threads_ok)
      FFTW_API(plan_with_nthreads)(1);
#endif
    FFTW_API(execute)(plan);
    FFTW_API(destroy_plan)(plan);
  }

  const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(nx) * static_cast<double>(ny) * static_cast<double>(nz));
#pragma omp parallel for
  for (size_t i = 0; i < nx; ++i)
    for (size_t j = 0; j < ny; ++j)
      for (size_t k = 0; k < nz; ++k)
        buf[(i * ny + j) * nzp + k] *= inv_sqrt_n;
}

//! Evaluate MUSIC2's 3D product Meyer scaling function for coarse-to-fine blending
inline double meyer_3d_blend(double kx, double ky, double kz,
                             double kmax_x, double kmax_y, double kmax_z) noexcept
{
  return Meyer_scaling_function(kx, kmax_x) *
         Meyer_scaling_function(ky, kmax_y) *
         Meyer_scaling_function(kz, kmax_z);
}

//! Cut out (nxc, nyc, nzc) sub-block from coarse level (m-1) in real space, wrapping if periodic
void extract_coarse_cutout(const GeneticHierarchyContext &ctx,
                           size_t m,
                           const LevelField &coarse,
                           std::vector<real_t> &rcoarse)
{
  assert(!coarse.is_fourier);
  const LevelGeometry &gf = ctx.levels[m];
  const LevelGeometry &gc = ctx.levels[m - 1];
  const size_t nxc = gf.nx / 2;
  const size_t nyc = gf.ny / 2;
  const size_t nzc = gf.nz / 2;
  const size_t nzcp = 2 * (nzc / 2 + 1);

  const auto start = ctx.coarse_cutout_start(m);

  if (!gc.is_periodic &&
      (start[0] < 0 || start[1] < 0 || start[2] < 0 ||
       start[0] + static_cast<int>(nxc) > static_cast<int>(gc.nx) ||
       start[1] + static_cast<int>(nyc) > static_cast<int>(gc.ny) ||
       start[2] + static_cast<int>(nzc) > static_cast<int>(gc.nz)))
  {
    throw std::runtime_error("Genetic coarse cutout on level " + std::to_string(gc.level) +
                             " falls outside parent patch bounds");
  }

  rcoarse.assign(nxc * nyc * nzcp, static_cast<real_t>(0.0));

#pragma omp parallel for
  for (size_t i = 0; i < nxc; ++i)
  {
    const size_t ic = gc.is_periodic ? static_cast<size_t>(wrap_index(start[0] + static_cast<int>(i), static_cast<int>(gc.nx)))
                                     : static_cast<size_t>(start[0] + static_cast<int>(i));
    for (size_t j = 0; j < nyc; ++j)
    {
      const size_t jc = gc.is_periodic ? static_cast<size_t>(wrap_index(start[1] + static_cast<int>(j), static_cast<int>(gc.ny)))
                                       : static_cast<size_t>(start[1] + static_cast<int>(j));
      for (size_t k = 0; k < nzc; ++k)
      {
        const size_t kc = gc.is_periodic ? static_cast<size_t>(wrap_index(start[2] + static_cast<int>(k), static_cast<int>(gc.nz)))
                                         : static_cast<size_t>(start[2] + static_cast<int>(k));
        rcoarse[(i * nyc + j) * nzcp + k] = coarse.real_at(ic, jc, kc);
      }
    }
  }
}

//! Adjoint of extract_coarse_cutout: scatter-add (nxc, nyc, nzc) real buffer back into coarse level (m-1)
void scatter_add_coarse_cutout(const GeneticHierarchyContext &ctx,
                               size_t m,
                               const std::vector<real_t> &rcoarse,
                               LevelField &coarse_grad)
{
  assert(!coarse_grad.is_fourier);
  const LevelGeometry &gf = ctx.levels[m];
  const LevelGeometry &gc = ctx.levels[m - 1];
  const size_t nxc = gf.nx / 2;
  const size_t nyc = gf.ny / 2;
  const size_t nzc = gf.nz / 2;
  const size_t nzcp = 2 * (nzc / 2 + 1);
  const auto start = ctx.coarse_cutout_start(m);

  // If nxc <= gc.nx (always true for proper zoom patches), each (ic, jc, kc) is unique so parallel loop is race-free.
  // If a degenerate cutout wraps onto itself, fall back to serial scatter-add.
  const bool injective = (nxc <= gc.nx && nyc <= gc.ny && nzc <= gc.nz);
  if (injective)
  {
#pragma omp parallel for
    for (size_t i = 0; i < nxc; ++i)
    {
      const size_t ic = gc.is_periodic ? static_cast<size_t>(wrap_index(start[0] + static_cast<int>(i), static_cast<int>(gc.nx)))
                                       : static_cast<size_t>(start[0] + static_cast<int>(i));
      for (size_t j = 0; j < nyc; ++j)
      {
        const size_t jc = gc.is_periodic ? static_cast<size_t>(wrap_index(start[1] + static_cast<int>(j), static_cast<int>(gc.ny)))
                                         : static_cast<size_t>(start[1] + static_cast<int>(j));
        for (size_t k = 0; k < nzc; ++k)
        {
          const size_t kc = gc.is_periodic ? static_cast<size_t>(wrap_index(start[2] + static_cast<int>(k), static_cast<int>(gc.nz)))
                                           : static_cast<size_t>(start[2] + static_cast<int>(k));
          coarse_grad.real_at(ic, jc, kc) += rcoarse[(i * nyc + j) * nzcp + k];
        }
      }
    }
  }
  else
  {
    for (size_t i = 0; i < nxc; ++i)
    {
      const size_t ic = static_cast<size_t>(wrap_index(start[0] + static_cast<int>(i), static_cast<int>(gc.nx)));
      for (size_t j = 0; j < nyc; ++j)
      {
        const size_t jc = static_cast<size_t>(wrap_index(start[1] + static_cast<int>(j), static_cast<int>(gc.ny)));
        for (size_t k = 0; k < nzc; ++k)
        {
          const size_t kc = static_cast<size_t>(wrap_index(start[2] + static_cast<int>(k), static_cast<int>(gc.nz)));
          coarse_grad.real_at(ic, jc, kc) += rcoarse[(i * nyc + j) * nzcp + k];
        }
      }
    }
  }
}

} // namespace

GeneticHierarchyContext::GeneticHierarchyContext(std::vector<LevelGeometry> levels_in,
                                                 std::function<double(double)> tf_in,
                                                 double potential_prefac_in,
                                                 double vfact_in,
                                                 std::function<double(double)> vel_tf_in)
    : levels(std::move(levels_in)),
      transfer_fn(std::move(tf_in)),
      velocity_transfer_fn(std::move(vel_tf_in)),
      potential_prefac(potential_prefac_in),
      vfact(vfact_in)
{
  if (levels.empty())
    throw std::runtime_error("GeneticHierarchyContext requires at least one grid level");

  auto cache = std::make_shared<FftPlanCache>();
  for (size_t m = 0; m < levels.size(); ++m)
  {
    cache->add_shape(levels[m].nx, levels[m].ny, levels[m].nz);
    if (m > 0)
      cache->add_shape(levels[m].nx / 2, levels[m].ny / 2, levels[m].nz / 2);
  }
  plan_cache = std::move(cache);
}

size_t GeneticHierarchyContext::num_dof() const noexcept
{
  size_t dof = levels[0].num_cells();
  for (size_t m = 1; m < levels.size(); ++m)
  {
    const auto &g = levels[m];
    const size_t int_cells = (g.nx - 2 * g.pad_x) * (g.ny - 2 * g.pad_y) * (g.nz - 2 * g.pad_z);
    dof += int_cells - int_cells / 8;
  }
  return dof;
}

std::array<int, 3> GeneticHierarchyContext::coarse_cutout_start(size_t m) const
{
  assert(m > 0 && m < levels.size());
  const LevelGeometry &gf = levels[m];
  const LevelGeometry &gc = levels[m - 1];

  // Global shifted cell index of first padded cell on level m and level m-1
  const int sf_x = gf.ox_abs - static_cast<int>(gf.pad_x);
  const int sf_y = gf.oy_abs - static_cast<int>(gf.pad_y);
  const int sf_z = gf.oz_abs - static_cast<int>(gf.pad_z);
  const int sc_x = gc.ox_abs - static_cast<int>(gc.pad_x);
  const int sc_y = gc.oy_abs - static_cast<int>(gc.pad_y);
  const int sc_z = gc.oz_abs - static_cast<int>(gc.pad_z);

  // Integer floor-division by 2 (safe even for negative shifted starts before wrapping)
  auto div2_floor = [](int v) -> int { return (v >= 0) ? (v / 2) : ((v - 1) / 2); };

  return {div2_floor(sf_x) - sc_x,
          div2_floor(sf_y) - sc_y,
          div2_floor(sf_z) - sc_z};
}

// ============================================================================
// LevelField
// ============================================================================

LevelField::LevelField(const LevelGeometry &g, std::shared_ptr<const FftPlanCache> plans)
    : geom(&g), plan_cache(std::move(plans)), data(g.nx * g.ny * g.nzp, static_cast<real_t>(0.0)), is_fourier(false)
{
}

void LevelField::zero()
{
  std::fill(data.begin(), data.end(), static_cast<real_t>(0.0));
}

void LevelField::copy_from_density_grid(const DensityGrid<real_t> &g)
{
  assert(geom != nullptr);
  assert(g.nx_ == geom->nx && g.ny_ == geom->ny && g.nz_ == geom->nz && g.nzp_ == geom->nzp);
  data = g.data_;
  is_fourier = false;
}

void LevelField::copy_to_density_grid(DensityGrid<real_t> &g) const
{
  assert(geom != nullptr);
  assert(!is_fourier);
  assert(g.nx_ == geom->nx && g.ny_ == geom->ny && g.nz_ == geom->nz && g.nzp_ == geom->nzp);
  g.data_ = data;
}

void LevelField::to_fourier()
{
  if (is_fourier)
    return;
  unitary_r2c(geom->nx, geom->ny, geom->nz, data, plan_cache.get());
  is_fourier = true;
}

void LevelField::to_real()
{
  if (!is_fourier)
    return;
  unitary_c2r(geom->nx, geom->ny, geom->nz, data, plan_cache.get());
  is_fourier = false;
}

double LevelField::inner_product(const LevelField &other) const
{
  assert(geom == other.geom ||
         (geom->nx == other.geom->nx && geom->ny == other.geom->ny && geom->nz == other.geom->nz));
  if (is_fourier != other.is_fourier)
  {
    LevelField tmp(other);
    if (is_fourier)
      tmp.to_fourier();
    else
      tmp.to_real();
    return inner_product(tmp);
  }

  double sum = 0.0;
  if (!is_fourier)
  {
    const size_t nx = geom->nx, ny = geom->ny, nz = geom->nz, nzp = geom->nzp;
#pragma omp parallel for reduction(+ : sum)
    for (size_t i = 0; i < nx; ++i)
      for (size_t j = 0; j < ny; ++j)
        for (size_t k = 0; k < nz; ++k)
        {
          const size_t q = (i * ny + j) * nzp + k;
          sum += static_cast<double>(data[q]) * static_cast<double>(other.data[q]);
        }
  }
  else
  {
    const size_t nx = geom->nx, ny = geom->ny, nz = geom->nz;
    const size_t nzc = geom->nz_complex();
    const bool even_z = (nz % 2 == 0);
    const complex_t *ca = complex_ptr();
    const complex_t *cb = other.complex_ptr();

#pragma omp parallel for reduction(+ : sum)
    for (size_t i = 0; i < nx; ++i)
      for (size_t j = 0; j < ny; ++j)
        for (size_t k = 0; k < nzc; ++k)
        {
          const size_t q = (i * ny + j) * nzc + k;
          const double w = (k == 0 || (even_z && k == nz / 2)) ? 1.0 : 2.0;
          sum += w * (static_cast<double>(RE(ca[q])) * static_cast<double>(RE(cb[q])) +
                      static_cast<double>(IM(ca[q])) * static_cast<double>(IM(cb[q])));
        }
  }
  return sum;
}

double LevelField::norm2() const
{
  return inner_product(*this);
}

void LevelField::add_scaled(const LevelField &other, double scale)
{
  if (scale == 0.0)
    return;
  if (is_fourier != other.is_fourier)
  {
    LevelField tmp(other);
    if (is_fourier)
      tmp.to_fourier();
    else
      tmp.to_real();
    add_scaled(tmp, scale);
    return;
  }

  if (!is_fourier)
  {
    const size_t nx = geom->nx, ny = geom->ny, nz = geom->nz, nzp = geom->nzp;
#pragma omp parallel for
    for (size_t i = 0; i < nx; ++i)
      for (size_t j = 0; j < ny; ++j)
        for (size_t k = 0; k < nz; ++k)
        {
          const size_t q = (i * ny + j) * nzp + k;
          data[q] += static_cast<real_t>(scale * static_cast<double>(other.data[q]));
        }
  }
  else
  {
    const size_t ncomplex = geom->num_complex();
    complex_t *ca = complex_ptr();
    const complex_t *cb = other.complex_ptr();
#pragma omp parallel for
    for (size_t q = 0; q < ncomplex; ++q)
    {
      RE(ca[q]) += static_cast<real_t>(scale * static_cast<double>(RE(cb[q])));
      IM(ca[q]) += static_cast<real_t>(scale * static_cast<double>(IM(cb[q])));
    }
  }
}

void LevelField::scale(double factor)
{
  if (!is_fourier)
  {
    const size_t nx = geom->nx, ny = geom->ny, nz = geom->nz, nzp = geom->nzp;
#pragma omp parallel for
    for (size_t i = 0; i < nx; ++i)
      for (size_t j = 0; j < ny; ++j)
        for (size_t k = 0; k < nz; ++k)
          data[(i * ny + j) * nzp + k] *= static_cast<real_t>(factor);
  }
  else
  {
    const size_t ncomplex = geom->num_complex();
    complex_t *ca = complex_ptr();
#pragma omp parallel for
    for (size_t q = 0; q < ncomplex; ++q)
    {
      RE(ca[q]) *= static_cast<real_t>(factor);
      IM(ca[q]) *= static_cast<real_t>(factor);
    }
  }
}

void LevelField::apply_transfer_and_operator(const GeneticHierarchyContext &ctx,
                                             SpectralOperator op,
                                             bool is_adjoint)
{
  if (!plan_cache && ctx.plan_cache)
    plan_cache = ctx.plan_cache;
  to_fourier();

  const size_t nx = geom->nx, ny = geom->ny, nz = geom->nz;
  const size_t nzc = geom->nz_complex();
  const double kfac_x = 2.0 * M_PI / geom->lx[0];
  const double kfac_y = 2.0 * M_PI / geom->lx[1];
  const double kfac_z = 2.0 * M_PI / geom->lx[2];
  // Unitary conversion from white noise to delta matching convolution::perform:
  // T_unitary(k) = (2*pi / dx)^(3/2) * Tk(k)
  const double unitary_prefac = std::pow(2.0 * M_PI / geom->dx, 1.5);
  const bool is_vel = (op == SpectralOperator::VelocityX ||
                       op == SpectralOperator::VelocityY ||
                       op == SpectralOperator::VelocityZ);
  const auto &tf_active = (is_vel && ctx.velocity_transfer_fn) ? ctx.velocity_transfer_fn : ctx.transfer_fn;
  const double adj_sign = is_adjoint ? -1.0 : 1.0;

  complex_t *c = complex_ptr();

#pragma omp parallel for
  for (size_t i = 0; i < nx; ++i)
  {
    const double ki = (i <= nx / 2) ? static_cast<double>(i) : static_cast<double>(static_cast<long>(i) - static_cast<long>(nx));
    const double kx = ki * kfac_x;
    for (size_t j = 0; j < ny; ++j)
    {
      const double kj = (j <= ny / 2) ? static_cast<double>(j) : static_cast<double>(static_cast<long>(j) - static_cast<long>(ny));
      const double ky = kj * kfac_y;
      for (size_t k = 0; k < nzc; ++k)
      {
        const double kz = static_cast<double>(k) * kfac_z;
        const size_t q = (i * ny + j) * nzc + k;
        const double k2 = kx * kx + ky * ky + kz * kz;
        if (k2 == 0.0)
        {
          RE(c[q]) = 0.0;
          IM(c[q]) = 0.0;
          continue;
        }
        if (is_vel)
        {
          // Zero Nyquist plane along the differentiated axis (matches fft_poisson_plugin::gradient)
          if ((op == SpectralOperator::VelocityX && nx % 2 == 0 && i == nx / 2) ||
              (op == SpectralOperator::VelocityY && ny % 2 == 0 && j == ny / 2) ||
              (op == SpectralOperator::VelocityZ && nz % 2 == 0 && k == nz / 2))
          {
            RE(c[q]) = 0.0;
            IM(c[q]) = 0.0;
            continue;
          }
          const double kmag = std::sqrt(k2);
          const double kd = (op == SpectralOperator::VelocityX) ? kx : ((op == SpectralOperator::VelocityY) ? ky : kz);
          // Forward: +i * kd * vfact * Tk(k) / k^2; Adjoint (complex conjugate): -i * kd * vfact * Tk(k) / k^2
          const double alpha = adj_sign * unitary_prefac * tf_active(kmag) * ctx.vfact * kd / k2;
          const double re = static_cast<double>(RE(c[q]));
          const double im = static_cast<double>(IM(c[q]));
          RE(c[q]) = static_cast<real_t>(-alpha * im);
          IM(c[q]) = static_cast<real_t>(alpha * re);
        }
        else
        {
          const double kmag = std::sqrt(k2);
          double amp = unitary_prefac * tf_active(kmag);
          if (op == SpectralOperator::Potential)
            amp *= -ctx.potential_prefac / k2;

          RE(c[q]) *= static_cast<real_t>(amp);
          IM(c[q]) *= static_cast<real_t>(amp);
        }
      }
    }
  }
}

void LevelField::apply_isotropic_filter(const std::function<double(double)> &filter_fn)
{
  to_fourier();

  const size_t nx = geom->nx, ny = geom->ny;
  const size_t nzc = geom->nz_complex();
  const double kfac_x = 2.0 * M_PI / geom->lx[0];
  const double kfac_y = 2.0 * M_PI / geom->lx[1];
  const double kfac_z = 2.0 * M_PI / geom->lx[2];
  complex_t *c = complex_ptr();

#pragma omp parallel for
  for (size_t i = 0; i < nx; ++i)
  {
    const double ki = (i <= nx / 2) ? static_cast<double>(i) : static_cast<double>(static_cast<long>(i) - static_cast<long>(nx));
    const double kx = ki * kfac_x;
    for (size_t j = 0; j < ny; ++j)
    {
      const double kj = (j <= ny / 2) ? static_cast<double>(j) : static_cast<double>(static_cast<long>(j) - static_cast<long>(ny));
      const double ky = kj * kfac_y;
      for (size_t k = 0; k < nzc; ++k)
      {
        const double kz = static_cast<double>(k) * kfac_z;
        const double kmag = std::sqrt(kx * kx + ky * ky + kz * kz);
        const double w = filter_fn(kmag);
        const size_t q = (i * ny + j) * nzc + k;
        RE(c[q]) *= static_cast<real_t>(w);
        IM(c[q]) *= static_cast<real_t>(w);
      }
    }
  }
}

// ============================================================================
// MultiLevelField
// ============================================================================

MultiLevelField::MultiLevelField(const GeneticHierarchyContext &context)
    : ctx(&context)
{
  levels.reserve(context.num_levels());
  for (const auto &g : context.levels)
    levels.emplace_back(g, context.plan_cache);
}

void MultiLevelField::zero()
{
  for (auto &lf : levels)
    lf.zero();
}

void MultiLevelField::to_fourier()
{
  for (auto &lf : levels)
    lf.to_fourier();
}

void MultiLevelField::to_real()
{
  for (auto &lf : levels)
    lf.to_real();
}

double MultiLevelField::inner_product(const MultiLevelField &other) const
{
  assert(levels.size() == other.levels.size());
  double total = 0.0;
  for (size_t m = 0; m < levels.size(); ++m)
    total += levels[m].inner_product(other.levels[m]);
  return total;
}

double MultiLevelField::norm2() const
{
  return inner_product(*this);
}

void MultiLevelField::add_scaled(const MultiLevelField &other, double scale)
{
  assert(levels.size() == other.levels.size());
  for (size_t m = 0; m < levels.size(); ++m)
    levels[m].add_scaled(other.levels[m], scale);
}

void MultiLevelField::scale(double factor)
{
  for (auto &lf : levels)
    lf.scale(factor);
}

// ============================================================================
// Exact MUSIC2 Meyer Splicing Operators & Their Exact Adjoints
// ============================================================================

void apply_wnoise_meyer_splice(const GeneticHierarchyContext &ctx,
                               size_t m,
                               const LevelField &coarse_w,
                               const LevelField &fine_u,
                               LevelField &out_w)
{
  assert(m > 0 && m < ctx.num_levels());
  const LevelGeometry &gf = ctx.levels[m];
  assert(gf.nx % 2 == 0 && gf.ny % 2 == 0 && gf.nz % 2 == 0);
  const size_t nxf = gf.nx, nyf = gf.ny, nzf = gf.nz, nzfc = gf.nz_complex();
  const size_t nxc = nxf / 2, nyc = nyf / 2, nzc = nzf / 2, nzcc = nzc / 2 + 1;

  // 1. Cut out coarse patch in real space and unitary-FFT it
  LevelField coarse_real(coarse_w);
  coarse_real.to_real();
  std::vector<real_t> rcoarse;
  extract_coarse_cutout(ctx, m, coarse_real, rcoarse);
  unitary_r2c(nxc, nyc, nzc, rcoarse, ctx.plan_cache.get());
  const complex_t *ccoarse = reinterpret_cast<const complex_t *>(rcoarse.data());

  // 2. Start out_w from fine_u in Fourier space (modes outside coarse box have blend_fine = 1)
  out_w = fine_u;
  if (!out_w.plan_cache && ctx.plan_cache)
    out_w.plan_cache = ctx.plan_cache;
  out_w.to_fourier();
  complex_t *cfine = out_w.complex_ptr();

  // 3. Apply quadrature-mirror Meyer splice matching random_music_wnoise_generator.cc
  //    (in unitary basis, white-noise coarse embedding amplitude is 1.0, since sqrt(8)*sqrt(Nc)/sqrt(Nf) == 1)
  const double kmax_x = static_cast<double>(nxc / 2);
  const double kmax_y = static_cast<double>(nyc / 2);
  const double kmax_z = static_cast<double>(nzc / 2);
#pragma omp parallel for
  for (size_t i = 0; i < nxc; ++i)
  {
    const size_t ii = (i > nxc / 2) ? (i + nxf / 2) : i;
    const double kx = (i <= nxc / 2) ? static_cast<double>(i) : static_cast<double>(static_cast<long>(i) - static_cast<long>(nxc));
    for (size_t j = 0; j < nyc; ++j)
    {
      const size_t jj = (j > nyc / 2) ? (j + nyf / 2) : j;
      const double ky = (j <= nyc / 2) ? static_cast<double>(j) : static_cast<double>(static_cast<long>(j) - static_cast<long>(nyc));
      for (size_t k = 0; k < nzcc; ++k)
      {
        if (i == nxc / 2 || j == nyc / 2 || k == nzc / 2)
          continue;
        const double kz = static_cast<double>(k);
        const double blend_c = meyer_3d_blend(kx, ky, kz, kmax_x, kmax_y, kmax_z);
        if (blend_c == 0.0)
          continue;
        const double blend_f = std::sqrt(std::max(0.0, 1.0 - blend_c * blend_c));
        const double phase = -0.5 * M_PI * (kx / static_cast<double>(nxc) + ky / static_cast<double>(nyc) + kz / static_cast<double>(nzc));
        const std::complex<double> phasor(std::cos(phase), std::sin(phase));

        const size_t qc = (i * nyc + j) * nzcc + k;
        const size_t qf = (ii * nyf + jj) * nzfc + k;
        const std::complex<double> vc = std::complex<double>(RE(ccoarse[qc]), IM(ccoarse[qc])) * phasor;
        const std::complex<double> vf(RE(cfine[qf]), IM(cfine[qf]));
        const std::complex<double> v = blend_f * vf + blend_c * vc;
        RE(cfine[qf]) = static_cast<real_t>(v.real());
        IM(cfine[qf]) = static_cast<real_t>(v.imag());
      }
    }
  }
}

void apply_wnoise_meyer_splice_adjoint(const GeneticHierarchyContext &ctx,
                                       size_t m,
                                       const LevelField &g_m,
                                       LevelField &out_u_grad,
                                       LevelField &out_coarse_grad)
{
  assert(m > 0 && m < ctx.num_levels());
  const LevelGeometry &gf = ctx.levels[m];
  const size_t nxf = gf.nx, nyf = gf.ny, nzf = gf.nz, nzfc = gf.nz_complex();
  const size_t nxc = nxf / 2, nyc = nyf / 2, nzc = nzf / 2, nzcc = nzc / 2 + 1;
  const size_t nzcp = 2 * nzcc;

  // Ensure g_m is in Fourier space (copy if real)
  LevelField gf_fourier(g_m);
  if (!gf_fourier.plan_cache && ctx.plan_cache)
    gf_fourier.plan_cache = ctx.plan_cache;
  gf_fourier.to_fourier();
  const complex_t *cg = gf_fourier.complex_ptr();

  // out_u_grad = S_fine^T(g_m): starts as copy of g_m, multiplied by blend_f inside coarse mode box
  out_u_grad = gf_fourier;
  complex_t *cu = out_u_grad.complex_ptr();

  std::vector<real_t> rcoarse_grad(nxc * nyc * nzcp, static_cast<real_t>(0.0));
  complex_t *ccoarse_grad = reinterpret_cast<complex_t *>(rcoarse_grad.data());
  const double kmax_x = static_cast<double>(nxc / 2);
  const double kmax_y = static_cast<double>(nyc / 2);
  const double kmax_z = static_cast<double>(nzc / 2);

#pragma omp parallel for
  for (size_t i = 0; i < nxc; ++i)
  {
    const size_t ii = (i > nxc / 2) ? (i + nxf / 2) : i;
    const double kx = (i <= nxc / 2) ? static_cast<double>(i) : static_cast<double>(static_cast<long>(i) - static_cast<long>(nxc));
    for (size_t j = 0; j < nyc; ++j)
    {
      const size_t jj = (j > nyc / 2) ? (j + nyf / 2) : j;
      const double ky = (j <= nyc / 2) ? static_cast<double>(j) : static_cast<double>(static_cast<long>(j) - static_cast<long>(nyc));
      for (size_t k = 0; k < nzcc; ++k)
      {
        if (i == nxc / 2 || j == nyc / 2 || k == nzc / 2)
          continue;
        const double kz = static_cast<double>(k);
        const double blend_c = meyer_3d_blend(kx, ky, kz, kmax_x, kmax_y, kmax_z);
        if (blend_c == 0.0)
          continue;
        const double blend_f = std::sqrt(std::max(0.0, 1.0 - blend_c * blend_c));
        const double phase = -0.5 * M_PI * (kx / static_cast<double>(nxc) + ky / static_cast<double>(nyc) + kz / static_cast<double>(nzc));
        // Adjoint conjugates the phasor: exp(-i * phase)
        const std::complex<double> phasor_conj(std::cos(phase), -std::sin(phase));

        const size_t qc = (i * nyc + j) * nzcc + k;
        const size_t qf = (ii * nyf + jj) * nzfc + k;
        const std::complex<double> vg(RE(cg[qf]), IM(cg[qf]));

        RE(cu[qf]) = static_cast<real_t>(blend_f * vg.real());
        IM(cu[qf]) = static_cast<real_t>(blend_f * vg.imag());

        const std::complex<double> vc = blend_c * phasor_conj * vg;
        RE(ccoarse_grad[qc]) = static_cast<real_t>(vc.real());
        IM(ccoarse_grad[qc]) = static_cast<real_t>(vc.imag());
      }
    }
  }

  // Transform coarse cutout gradient to real space and scatter-add into out_coarse_grad (real space)
  unitary_c2r(nxc, nyc, nzc, rcoarse_grad, ctx.plan_cache.get());
  const bool was_fourier = out_coarse_grad.is_fourier;
  if (was_fourier)
    out_coarse_grad.to_real();
  scatter_add_coarse_cutout(ctx, m, rcoarse_grad, out_coarse_grad);
  if (was_fourier)
    out_coarse_grad.to_fourier();
}

void apply_density_meyer_splice(const GeneticHierarchyContext &ctx,
                                size_t m,
                                const LevelField &coarse_d,
                                const LevelField &fine_d_raw,
                                LevelField &out_d,
                                bool detrend_linear)
{
  assert(m > 0 && m < ctx.num_levels());
  const LevelGeometry &gf = ctx.levels[m];
  const size_t nxf = gf.nx, nyf = gf.ny, nzf = gf.nz, nzfc = gf.nz_complex();
  const size_t nxc = nxf / 2, nyc = nyf / 2, nzc = nzf / 2, nzcc = nzc / 2 + 1;
  const size_t nzcp = 2 * nzcc;

  // 1. Cut out coarse patch in real space
  LevelField coarse_real(coarse_d);
  if (!coarse_real.plan_cache && ctx.plan_cache)
    coarse_real.plan_cache = ctx.plan_cache;
  coarse_real.to_real();
  std::vector<real_t> rcoarse;
  extract_coarse_cutout(ctx, m, coarse_real, rcoarse);

  // Optional separable 3D face-to-face linear detrending for long-range 1/k^2 potentials:
  // subtracts T_c(i,j,k) = gx*xi_c(i) + gy*eta_c(j) + gz*zeta_c(k) before periodic FFT,
  // eliminating periodic sawtooth jumps across the cutout boundary, and restores T_f analytically on the fine grid.
  double gx = 0.0, gy = 0.0, gz = 0.0;
  if (detrend_linear)
  {
    if (nxc > 1)
    {
      double diff_x = 0.0;
      for (size_t j = 0; j < nyc; ++j)
        for (size_t k = 0; k < nzc; ++k)
          diff_x += static_cast<double>(rcoarse[((nxc - 1) * nyc + j) * nzcp + k]) -
                    static_cast<double>(rcoarse[(0 * nyc + j) * nzcp + k]);
      gx = diff_x / (static_cast<double>(nxc - 1) * static_cast<double>(nyc) * static_cast<double>(nzc));
    }
    if (nyc > 1)
    {
      double diff_y = 0.0;
      for (size_t i = 0; i < nxc; ++i)
        for (size_t k = 0; k < nzc; ++k)
          diff_y += static_cast<double>(rcoarse[(i * nyc + (nyc - 1)) * nzcp + k]) -
                    static_cast<double>(rcoarse[(i * nyc + 0) * nzcp + k]);
      gy = diff_y / (static_cast<double>(nxc) * static_cast<double>(nyc - 1) * static_cast<double>(nzc));
    }
    if (nzc > 1)
    {
      double diff_z = 0.0;
      for (size_t i = 0; i < nxc; ++i)
        for (size_t j = 0; j < nyc; ++j)
          diff_z += static_cast<double>(rcoarse[(i * nyc + j) * nzcp + (nzc - 1)]) -
                    static_cast<double>(rcoarse[(i * nyc + j) * nzcp + 0]);
      gz = diff_z / (static_cast<double>(nxc) * static_cast<double>(nyc) * static_cast<double>(nzc - 1));
    }

    const double cx = 0.5 * static_cast<double>(nxc - 1);
    const double cy = 0.5 * static_cast<double>(nyc - 1);
    const double cz = 0.5 * static_cast<double>(nzc - 1);
#pragma omp parallel for
    for (size_t i = 0; i < nxc; ++i)
    {
      const double tx = gx * (static_cast<double>(i) - cx);
      for (size_t j = 0; j < nyc; ++j)
      {
        const double txy = tx + gy * (static_cast<double>(j) - cy);
        for (size_t k = 0; k < nzc; ++k)
        {
          const double t = txy + gz * (static_cast<double>(k) - cz);
          rcoarse[(i * nyc + j) * nzcp + k] -= static_cast<real_t>(t);
        }
      }
    }
  }

  unitary_r2c(nxc, nyc, nzc, rcoarse, ctx.plan_cache.get());
  const complex_t *ccoarse = reinterpret_cast<const complex_t *>(rcoarse.data());

  // 2. Copy fine_d_raw in Fourier space
  out_d = fine_d_raw;
  if (!out_d.plan_cache && ctx.plan_cache)
    out_d.plan_cache = ctx.plan_cache;
  out_d.to_fourier();
  complex_t *cfine = out_d.complex_ptr();

  // 3. Splice matching densities.cc fft_interpolate:
  //    blend_coarse = Meyer(k, nc/4) (integer division), blend_fine = 1 - blend_coarse,
  //    unitary density scaling factor = 8 * sqrt(Nc) / sqrt(Nf) = sqrt(8).
  const double sqrt8 = std::sqrt(8.0);
  const double kmax_x = static_cast<double>(nxc / 4);
  const double kmax_y = static_cast<double>(nyc / 4);
  const double kmax_z = static_cast<double>(nzc / 4);
#pragma omp parallel for
  for (size_t i = 0; i < nxc; ++i)
  {
    const size_t ii = (i > nxc / 2) ? (i + nxf / 2) : i;
    const double kx = (i <= nxc / 2) ? static_cast<double>(i) : static_cast<double>(static_cast<long>(i) - static_cast<long>(nxc));
    for (size_t j = 0; j < nyc; ++j)
    {
      const size_t jj = (j > nyc / 2) ? (j + nyf / 2) : j;
      const double ky = (j <= nyc / 2) ? static_cast<double>(j) : static_cast<double>(static_cast<long>(j) - static_cast<long>(nyc));
      for (size_t k = 0; k < nzcc; ++k)
      {
        const double kz = static_cast<double>(k);
        const double blend_c = meyer_3d_blend(kx, ky, kz, kmax_x, kmax_y, kmax_z);
        if (blend_c == 0.0)
          continue;
        const double blend_f = 1.0 - blend_c;
        const double phase = -0.5 * M_PI * (kx / static_cast<double>(nxc) + ky / static_cast<double>(nyc) + kz / static_cast<double>(nzc));
        const std::complex<double> phasor(std::cos(phase), std::sin(phase));

        const size_t qc = (i * nyc + j) * nzcc + k;
        const size_t qf = (ii * nyf + jj) * nzfc + k;
        const std::complex<double> vc = std::complex<double>(RE(ccoarse[qc]), IM(ccoarse[qc])) * phasor * sqrt8;
        const std::complex<double> vf(RE(cfine[qf]), IM(cfine[qf]));
        const std::complex<double> v = blend_f * vf + blend_c * vc;
        RE(cfine[qf]) = static_cast<real_t>(v.real());
        IM(cfine[qf]) = static_cast<real_t>(v.imag());
      }
    }
  }

  out_d.to_real();

  if (detrend_linear)
  {
    // Add back T_f(i_f, j_f, k_f) in coarse cell units: xi_f(i_f) = 0.5 * (i_f - 0.5 * (nxf - 1))
    const double cfx = 0.5 * static_cast<double>(nxf - 1);
    const double cfy = 0.5 * static_cast<double>(nyf - 1);
    const double cfz = 0.5 * static_cast<double>(nzf - 1);
#pragma omp parallel for
    for (size_t i = 0; i < nxf; ++i)
    {
      const double tx = gx * 0.5 * (static_cast<double>(i) - cfx);
      for (size_t j = 0; j < nyf; ++j)
      {
        const double txy = tx + gy * 0.5 * (static_cast<double>(j) - cfy);
        for (size_t k = 0; k < nzf; ++k)
        {
          const double t = txy + gz * 0.5 * (static_cast<double>(k) - cfz);
          out_d.real_at(i, j, k) += static_cast<real_t>(t);
        }
      }
    }
  }
}

void apply_density_meyer_splice_adjoint(const GeneticHierarchyContext &ctx,
                                        size_t m,
                                        const LevelField &p_m,
                                        LevelField &out_fine_raw_grad,
                                        LevelField &out_coarse_grad,
                                        bool detrend_linear)
{
  assert(m > 0 && m < ctx.num_levels());
  const LevelGeometry &gf = ctx.levels[m];
  const size_t nxf = gf.nx, nyf = gf.ny, nzf = gf.nz, nzfc = gf.nz_complex();
  const size_t nxc = nxf / 2, nyc = nyf / 2, nzc = nzf / 2, nzcc = nzc / 2 + 1;
  const size_t nzcp = 2 * nzcc;

  // If detrend_linear is active, evaluate R_f^T(p_m) in real space before Fourier transform
  double rf_dot_x = 0.0, rf_dot_y = 0.0, rf_dot_z = 0.0;
  LevelField pf_work(p_m);
  if (!pf_work.plan_cache && ctx.plan_cache)
    pf_work.plan_cache = ctx.plan_cache;
  if (detrend_linear)
  {
    pf_work.to_real();
    const double cfx = 0.5 * static_cast<double>(nxf - 1);
    const double cfy = 0.5 * static_cast<double>(nyf - 1);
    const double cfz = 0.5 * static_cast<double>(nzf - 1);
#pragma omp parallel for reduction(+ : rf_dot_x, rf_dot_y, rf_dot_z)
    for (size_t i = 0; i < nxf; ++i)
    {
      const double xif = 0.5 * (static_cast<double>(i) - cfx);
      for (size_t j = 0; j < nyf; ++j)
      {
        const double etaf = 0.5 * (static_cast<double>(j) - cfy);
        for (size_t k = 0; k < nzf; ++k)
        {
          const double zetaf = 0.5 * (static_cast<double>(k) - cfz);
          const double pv = static_cast<double>(pf_work.real_at(i, j, k));
          rf_dot_x += xif * pv;
          rf_dot_y += etaf * pv;
          rf_dot_z += zetaf * pv;
        }
      }
    }
  }

  pf_work.to_fourier();
  const complex_t *cp = pf_work.complex_ptr();

  out_fine_raw_grad = pf_work;
  complex_t *cf_grad = out_fine_raw_grad.complex_ptr();

  std::vector<real_t> rcoarse_grad(nxc * nyc * nzcp, static_cast<real_t>(0.0));
  complex_t *ccoarse_grad = reinterpret_cast<complex_t *>(rcoarse_grad.data());
  const double sqrt8 = std::sqrt(8.0);
  const double kmax_x = static_cast<double>(nxc / 4);
  const double kmax_y = static_cast<double>(nyc / 4);
  const double kmax_z = static_cast<double>(nzc / 4);

#pragma omp parallel for
  for (size_t i = 0; i < nxc; ++i)
  {
    const size_t ii = (i > nxc / 2) ? (i + nxf / 2) : i;
    const double kx = (i <= nxc / 2) ? static_cast<double>(i) : static_cast<double>(static_cast<long>(i) - static_cast<long>(nxc));
    for (size_t j = 0; j < nyc; ++j)
    {
      const size_t jj = (j > nyc / 2) ? (j + nyf / 2) : j;
      const double ky = (j <= nyc / 2) ? static_cast<double>(j) : static_cast<double>(static_cast<long>(j) - static_cast<long>(nyc));
      for (size_t k = 0; k < nzcc; ++k)
      {
        const double kz = static_cast<double>(k);
        const double blend_c = meyer_3d_blend(kx, ky, kz, kmax_x, kmax_y, kmax_z);
        if (blend_c == 0.0)
          continue;
        const double blend_f = 1.0 - blend_c;
        const double phase = -0.5 * M_PI * (kx / static_cast<double>(nxc) + ky / static_cast<double>(nyc) + kz / static_cast<double>(nzc));
        const std::complex<double> phasor_conj(std::cos(phase), -std::sin(phase));

        const size_t qc = (i * nyc + j) * nzcc + k;
        const size_t qf = (ii * nyf + jj) * nzfc + k;
        const std::complex<double> vp(RE(cp[qf]), IM(cp[qf]));

        RE(cf_grad[qf]) = static_cast<real_t>(blend_f * vp.real());
        IM(cf_grad[qf]) = static_cast<real_t>(blend_f * vp.imag());

        const std::complex<double> vc = sqrt8 * blend_c * phasor_conj * vp;
        RE(ccoarse_grad[qc]) = static_cast<real_t>(vc.real());
        IM(ccoarse_grad[qc]) = static_cast<real_t>(vc.imag());
      }
    }
  }

  unitary_c2r(nxc, nyc, nzc, rcoarse_grad, ctx.plan_cache.get());

  if (detrend_linear)
  {
    // Exact transpose of linear detrending: grad_rc = qc + G^T(R_f^T p - R_c^T qc)
    const double cx = 0.5 * static_cast<double>(nxc - 1);
    const double cy = 0.5 * static_cast<double>(nyc - 1);
    const double cz = 0.5 * static_cast<double>(nzc - 1);
    double rc_dot_x = 0.0, rc_dot_y = 0.0, rc_dot_z = 0.0;
#pragma omp parallel for reduction(+ : rc_dot_x, rc_dot_y, rc_dot_z)
    for (size_t i = 0; i < nxc; ++i)
    {
      const double xic = static_cast<double>(i) - cx;
      for (size_t j = 0; j < nyc; ++j)
      {
        const double etac = static_cast<double>(j) - cy;
        for (size_t k = 0; k < nzc; ++k)
        {
          const double zetac = static_cast<double>(k) - cz;
          const double qv = static_cast<double>(rcoarse_grad[(i * nyc + j) * nzcp + k]);
          rc_dot_x += xic * qv;
          rc_dot_y += etac * qv;
          rc_dot_z += zetac * qv;
        }
      }
    }

    const double hx = rf_dot_x - rc_dot_x;
    const double hy = rf_dot_y - rc_dot_y;
    const double hz = rf_dot_z - rc_dot_z;

    if (nxc > 1)
    {
      const double wx = hx / (static_cast<double>(nxc - 1) * static_cast<double>(nyc) * static_cast<double>(nzc));
      for (size_t j = 0; j < nyc; ++j)
        for (size_t k = 0; k < nzc; ++k)
        {
          rcoarse_grad[((nxc - 1) * nyc + j) * nzcp + k] += static_cast<real_t>(wx);
          rcoarse_grad[(0 * nyc + j) * nzcp + k] -= static_cast<real_t>(wx);
        }
    }
    if (nyc > 1)
    {
      const double wy = hy / (static_cast<double>(nxc) * static_cast<double>(nyc - 1) * static_cast<double>(nzc));
      for (size_t i = 0; i < nxc; ++i)
        for (size_t k = 0; k < nzc; ++k)
        {
          rcoarse_grad[(i * nyc + (nyc - 1)) * nzcp + k] += static_cast<real_t>(wy);
          rcoarse_grad[(i * nyc + 0) * nzcp + k] -= static_cast<real_t>(wy);
        }
    }
    if (nzc > 1)
    {
      const double wz = hz / (static_cast<double>(nxc) * static_cast<double>(nyc) * static_cast<double>(nzc - 1));
      for (size_t i = 0; i < nxc; ++i)
        for (size_t j = 0; j < nyc; ++j)
        {
          rcoarse_grad[(i * nyc + j) * nzcp + (nzc - 1)] += static_cast<real_t>(wz);
          rcoarse_grad[(i * nyc + j) * nzcp + 0] -= static_cast<real_t>(wz);
        }
    }
  }

  const bool was_fourier = out_coarse_grad.is_fourier;
  if (was_fourier)
    out_coarse_grad.to_real();
  scatter_add_coarse_cutout(ctx, m, rcoarse_grad, out_coarse_grad);
  if (was_fourier)
    out_coarse_grad.to_fourier();
}

// ============================================================================
// High-Level Forward & Adjoint Pipeline
// ============================================================================

MultiLevelField forward_field_from_wnoise(const GeneticHierarchyContext &ctx,
                                          const MultiLevelField &wnoise,
                                          SpectralOperator op)
{
  MultiLevelField out(ctx);
  const size_t nlevels = ctx.num_levels();
  const bool detrend_linear = (op == SpectralOperator::Potential);

  // Level 0: convolve base periodic grid
  out.levels[0] = wnoise.levels[0];
  out.levels[0].apply_transfer_and_operator(ctx, op, false);
  out.levels[0].to_real();

  // Refinement levels: convolve and splice parent -> child sequentially (matches GenerateDensityHierarchy)
  for (size_t m = 1; m < nlevels; ++m)
  {
    LevelField raw = wnoise.levels[m];
    raw.apply_transfer_and_operator(ctx, op, false);
    apply_density_meyer_splice(ctx, m, out.levels[m - 1], raw, out.levels[m], detrend_linear);
  }

  return out;
}

void apply_independent_update_to_wnoise(const GeneticHierarchyContext &ctx,
                                        const MultiLevelField &delta_u,
                                        MultiLevelField &wnoise)
{
  const size_t nlevels = ctx.num_levels();
  assert(delta_u.num_levels() == nlevels && wnoise.num_levels() == nlevels);

  // Propagate dw_0 = du_0, dw_m = S_coarse(dw_{m-1}) + S_fine(du_m) top-down
  MultiLevelField delta_w(ctx);
  delta_w.levels[0] = delta_u.levels[0];
  delta_w.levels[0].to_fourier();

  for (size_t m = 1; m < nlevels; ++m)
  {
    apply_wnoise_meyer_splice(ctx, m, delta_w.levels[m - 1], delta_u.levels[m], delta_w.levels[m]);
  }

  for (size_t m = 0; m < nlevels; ++m)
  {
    wnoise.levels[m].add_scaled(delta_w.levels[m], 1.0);
  }
}

MultiLevelField adjoint_multilevel_covector_to_independent_wnoise(const GeneticHierarchyContext &ctx,
                                                                  const MultiLevelField &a_levels,
                                                                  SpectralOperator op)
{
  const size_t nlevels = ctx.num_levels();
  assert(a_levels.num_levels() == nlevels);
  const bool detrend_linear = (op == SpectralOperator::Potential);

  // Step 1: Backward through density Meyer splicing & transfer convolution (field -> w)
  MultiLevelField p = a_levels;
  p.to_real();

  MultiLevelField g_w(ctx);
  for (size_t m = nlevels; m-- > 1;)
  {
    LevelField raw_grad(ctx.levels[m], ctx.plan_cache);
    apply_density_meyer_splice_adjoint(ctx, m, p.levels[m], raw_grad, p.levels[m - 1], detrend_linear);
    raw_grad.apply_transfer_and_operator(ctx, op, true);
    g_w.levels[m] = std::move(raw_grad);
  }
  g_w.levels[0] = p.levels[0];
  g_w.levels[0].apply_transfer_and_operator(ctx, op, true);

  // Step 2: Backward through white-noise Meyer splicing (w -> independent u)
  MultiLevelField c_u(ctx);
  for (size_t m = nlevels; m-- > 1;)
  {
    apply_wnoise_meyer_splice_adjoint(ctx, m, g_w.levels[m], c_u.levels[m], g_w.levels[m - 1]);
  }
  c_u.levels[0] = std::move(g_w.levels[0]);
  c_u.to_fourier();

  return c_u;
}

MultiLevelField adjoint_finest_covector_to_independent_wnoise(const GeneticHierarchyContext &ctx,
                                                              const LevelField &a_finest,
                                                              SpectralOperator op)
{
  MultiLevelField a_levels(ctx);
  a_levels.zero();
  a_levels.levels.back() = a_finest;
  return adjoint_multilevel_covector_to_independent_wnoise(ctx, a_levels, op);
}

} // namespace genetic
