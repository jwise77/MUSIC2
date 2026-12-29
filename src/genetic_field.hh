// This file is part of MUSIC2
// A software package to generate ICs for cosmological simulations
//
// Multi-level unitary FFT field representation, Meyer splicing, and exact adjoint
// operators matching MUSIC2's hierarchical white-noise and density pipeline.

#pragma once

#include <complex>
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "density_grid.hh"
#include "general.hh"
#include "genetic_region.hh"

namespace genetic
{

//! Spectral operator applied on each level during forward density / potential / velocity evaluation
enum class SpectralOperator
{
  Identity,   //!< Overdensity delta(k)
  Potential,  //!< Dimensionless Newtonian potential Phi(k)/c^2 = -prefac * delta(k) / k^2
  VelocityX,  //!< Linear 1LPT velocity vx(k) = +i * kx * vfact * theta(k) / k^2
  VelocityY,  //!< Linear 1LPT velocity vy(k) = +i * ky * vfact * theta(k) / k^2
  VelocityZ   //!< Linear 1LPT velocity vz(k) = +i * kz * vfact * theta(k) / k^2
};

//! Opaque RAII cache of multi-threaded FFTW plans shared across a GeneticHierarchyContext and its LevelFields
struct FftPlanCache;

//! Holds per-level FFTW plans and grid geometries shared across multi-level genetic fields
class GeneticHierarchyContext
{
public:
  std::vector<LevelGeometry> levels;
  std::function<double(double)> transfer_fn;          //!< Density Tk(k) = sqrt(pnorm)*k^(ns/2)*T_delta(k) for k in h/Mpc (0 at k=0)
  std::function<double(double)> velocity_transfer_fn; //!< Optional velocity Tk(k) (defaults to transfer_fn if empty)
  double potential_prefac = 0.0;                      //!< 1.5 * Omega_m0 / a * (100 / c_km_s)^2 in (h/Mpc)^2
  double vfact = 0.0;                                 //!< Effective velocity factor matching MUSIC2 main.cc
  std::shared_ptr<const FftPlanCache> plan_cache;     //!< Shared pre-built multi-threaded FFTW plans

  GeneticHierarchyContext(std::vector<LevelGeometry> levels_in,
                          std::function<double(double)> tf_in,
                          double potential_prefac_in,
                          double vfact_in,
                          std::function<double(double)> vel_tf_in = {});

  size_t num_levels() const noexcept { return levels.size(); }

  //! Total independent degrees of freedom across all levels
  size_t num_dof() const noexcept;

  //! Compute coarse cutout start indices on level m-1 covering padded fine level m
  std::array<int, 3> coarse_cutout_start(size_t m) const;
};

//! Single-level 3D field in FFTW r2c padded storage with unitary DFT normalization
class LevelField
{
public:
  const LevelGeometry *geom = nullptr;
  std::shared_ptr<const FftPlanCache> plan_cache;
  std::vector<real_t> data; //!< Size nx * ny * nzp (real space or complex_t r2c view)
  bool is_fourier = false;

  LevelField() = default;
  explicit LevelField(const LevelGeometry &g,
                      std::shared_ptr<const FftPlanCache> plans = nullptr);

  void zero();
  void copy_from_density_grid(const DensityGrid<real_t> &g);
  void copy_to_density_grid(DensityGrid<real_t> &g) const;

  inline real_t &real_at(size_t i, size_t j, size_t k) noexcept
  {
    return data[(i * geom->ny + j) * geom->nzp + k];
  }

  inline const real_t &real_at(size_t i, size_t j, size_t k) const noexcept
  {
    return data[(i * geom->ny + j) * geom->nzp + k];
  }

  inline complex_t *complex_ptr() noexcept
  {
    return reinterpret_cast<complex_t *>(data.data());
  }

  inline const complex_t *complex_ptr() const noexcept
  {
    return reinterpret_cast<const complex_t *>(data.data());
  }

  //! Unitary forward FFT: tilde_f(k) = (1 / sqrt(N)) * sum_x f(x) exp(-i k.x)
  void to_fourier();

  //! Unitary inverse FFT: f(x) = (1 / sqrt(N)) * sum_k tilde_f(k) exp(+i k.x)
  void to_real();

  //! Exact Parseval inner product <this, other> (works in either real or Fourier space)
  double inner_product(const LevelField &other) const;

  //! Squared Euclidean norm ||this||^2
  double norm2() const;

  //! In-place scaled addition: this += scale * other (both converted to matching representation)
  void add_scaled(const LevelField &other, double scale);

  //! In-place scalar multiply
  void scale(double factor);

  //! Apply isotropic transfer amplitude T_unitary(k) = (2*pi / dx)^(3/2) * Tk(k) and optional spectral operator.
  //! Set is_adjoint = true for reverse-mode adjoint propagation (conjugates anti-Hermitian +i*k_d velocity operators).
  void apply_transfer_and_operator(const GeneticHierarchyContext &ctx,
                                   SpectralOperator op = SpectralOperator::Identity,
                                   bool is_adjoint = false);

  //! Apply an isotropic k-space filter f(k_mpch) in Fourier space
  void apply_isotropic_filter(const std::function<double(double)> &filter_fn);
};

//! Multi-level 3D field across TF levels m = 0 .. L-1 (levelmin_TF .. levelmax)
class MultiLevelField
{
public:
  const GeneticHierarchyContext *ctx = nullptr;
  std::vector<LevelField> levels;

  MultiLevelField() = default;
  explicit MultiLevelField(const GeneticHierarchyContext &context);

  size_t num_levels() const noexcept { return levels.size(); }

  void zero();
  void to_fourier();
  void to_real();

  double inner_product(const MultiLevelField &other) const;
  double norm2() const;
  void add_scaled(const MultiLevelField &other, double scale);
  void scale(double factor);
};

//! Exact MUSIC2 white-noise coarse-to-fine Meyer splice:
//! Computes S_coarse(coarse_w) + S_fine(fine_u) on level m (matching random_music_wnoise_generator.cc).
//! Here coarse_w is on level m-1, fine_u is on level m; result is written to out_w on level m (in Fourier space).
void apply_wnoise_meyer_splice(const GeneticHierarchyContext &ctx,
                               size_t m,
                               const LevelField &coarse_w,
                               const LevelField &fine_u,
                               LevelField &out_w);

//! Exact adjoint of white-noise Meyer splice on level m:
//! Given adjoint g_m (on level m), sets out_u_grad = S_fine^T(g_m) on level m and
//! accumulates out_coarse_grad += S_coarse^T(g_m) on level m-1.
void apply_wnoise_meyer_splice_adjoint(const GeneticHierarchyContext &ctx,
                                       size_t m,
                                       const LevelField &g_m,
                                       LevelField &out_u_grad,
                                       LevelField &out_coarse_grad);

//! Exact MUSIC2 density coarse-to-fine Meyer splice (matching densities.cc fft_interpolate):
//! Combines coarse_d (level m-1) and fine_d_raw (level m) into out_d (level m, real space).
//! When detrend_linear = true (for long-range 1/k^2 Potential fields), subtracts the separable 3D
//! face-to-face linear ramp from the coarse cutout prior to periodic FFT and adds it analytically on the fine grid.
void apply_density_meyer_splice(const GeneticHierarchyContext &ctx,
                                size_t m,
                                const LevelField &coarse_d,
                                const LevelField &fine_d_raw,
                                LevelField &out_d,
                                bool detrend_linear = false);

//! Exact adjoint of density Meyer splice (fft_interpolate) on level m:
//! Given adjoint p_m (level m), sets out_fine_raw_grad = D_fine^T(p_m) on level m and
//! accumulates out_coarse_grad += D_coarse^T(p_m) on level m-1.
void apply_density_meyer_splice_adjoint(const GeneticHierarchyContext &ctx,
                                        size_t m,
                                        const LevelField &p_m,
                                        LevelField &out_fine_raw_grad,
                                        LevelField &out_coarse_grad,
                                        bool detrend_linear = false);

//! Forward operator: given full MUSIC2 white-noise hierarchy w = (w_0, ..., w_{L-1}),
//! produces the spliced composite field (delta, Phi/c^2, or Psi) on all levels, matching GenerateDensityHierarchy.
MultiLevelField forward_field_from_wnoise(const GeneticHierarchyContext &ctx,
                                          const MultiLevelField &wnoise,
                                          SpectralOperator op = SpectralOperator::Identity);

//! Forward update propagation: given independent per-level white-noise updates du = (du_0, ..., du_{L-1}),
//! computes MUSIC2-consistent white-noise updates dw = (dw_0, ..., dw_{L-1}) and adds them to wnoise in-place.
void apply_independent_update_to_wnoise(const GeneticHierarchyContext &ctx,
                                        const MultiLevelField &delta_u,
                                        MultiLevelField &wnoise);

//! Exact reverse-mode adjoint of (u -> w -> spliced field on finest level L-1):
//! Given a real-space covector a_finest on level L-1 (and spectral operator op),
//! returns the exact multi-level white-noise covector c^{(u)} = (c_0, ..., c_{L-1}) in Fourier space
//! satisfying <c^{(u)}, du> == <a_finest, d(field_{L-1})> to machine precision.
MultiLevelField adjoint_finest_covector_to_independent_wnoise(const GeneticHierarchyContext &ctx,
                                                              const LevelField &a_finest,
                                                              SpectralOperator op = SpectralOperator::Identity);

//! Exact reverse-mode adjoint when covectors live on all levels (used for multi-level quadratic operators if needed)
MultiLevelField adjoint_multilevel_covector_to_independent_wnoise(const GeneticHierarchyContext &ctx,
                                                                  const MultiLevelField &a_levels,
                                                                  SpectralOperator op = SpectralOperator::Identity);

} // namespace genetic
