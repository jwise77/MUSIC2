// This file is part of MUSIC2
// A software package to generate ICs for cosmological simulations
//
// Genetic modification observables (linear & quadratic filtered variance)
// and ModificationManager orchestration.

#pragma once

#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "config_file.hh"
#include "cosmology_calculator.hh"
#include "genetic_field.hh"
#include "genetic_region.hh"
#include "random.hh"

namespace genetic
{

//! Supported genetic modification observables
enum class QuantityType
{
  Overdensity,
  Potential,
  Vx,
  Vy,
  Vz,
  Lx,
  Ly,
  Lz,
  Variance
};

//! Target interpretation mode
enum class TargetType
{
  Relative,
  Absolute
};

//! Specification of one requested modification mod[i]
struct ModificationSpec
{
  size_t index = 0;
  std::string region_name;
  QuantityType quantity = QuantityType::Overdensity;
  TargetType target_type = TargetType::Relative;
  double target_value = 1.0;
  double filtering_scale_mpch = -1.0; //!< Required for Variance (in Mpc/h)
};

//! Specification of one extra read-only diagnostic entry from [genetic]/calculate
struct DiagnosticSpec
{
  std::string region_name;
  QuantityType quantity = QuantityType::Overdensity;
  double filtering_scale_mpch = -1.0;
};

//! Outcome record for one modification after running the solver
struct ModificationResult
{
  ModificationSpec spec;
  double before_value = 0.0;
  double target_resolved = 0.0;
  double after_value = 0.0;
};

//! Summary of a full genetic modification solve
struct SolveSummary
{
  std::vector<ModificationResult> mod_results;
  std::vector<std::pair<DiagnosticSpec, std::pair<double, double>>> diag_results; //!< (spec, (before, after))
  double delta_chi2_linear = 0.0;
  double delta_chi2_quadratic = 0.0;
  double delta_chi2_total = 0.0;
  double chi2_base_before = 0.0;
  double chi2_base_after = 0.0;
  size_t num_dof = 0;
};

//! Parse quantity string ("overdensity", "potential", "vx", "vy", "vz", "Lx", "Ly", "Lz", "variance")
QuantityType parse_quantity_type(const std::string &str);
std::string quantity_to_string(QuantityType q);
std::string quantity_units_string(QuantityType q, bool linear_z0);
bool is_quadratic_quantity(QuantityType q) noexcept;
bool is_angular_momentum_quantity(QuantityType q) noexcept;
SpectralOperator spectral_operator_for_quantity(QuantityType q) noexcept;

//! Parse target type string ("relative" | "absolute")
TargetType parse_target_type(const std::string &str);

//! Parse and strictly validate all [genetic] global keys and indexed mod[<idx>].* entries
std::vector<ModificationSpec> parse_genetic_modifications(const config_file &cf,
                                                          UnitMode units,
                                                          double boxlength);

//! Build the finest-level real-space localization covector a_finest for any single-operator linear observable
//! (Overdensity, Potential, Vx, Vy, Vz)
LevelField build_linear_localization_covector(const LevelGeometry &finest_geom,
                                              const FlaggedRegion &region,
                                              size_t finest_level_idx,
                                              QuantityType q,
                                              double linear_scale = 1.0);

//! Build the pair of finest-level real-space localization covectors and velocity operators
//! for specific angular momentum observables (Lx, Ly, Lz):
//! L_dir = <cov_pos, v_{dir+2}> + <cov_neg, v_{dir+1}>
void build_angular_momentum_covectors(const LevelGeometry &finest_geom,
                                      const FlaggedRegion &region,
                                      size_t finest_level_idx,
                                      QuantityType q,
                                      LevelField &cov_pos,
                                      SpectralOperator &op_pos,
                                      LevelField &cov_neg,
                                      SpectralOperator &op_neg);

//! High-pass Fermi filter used by Rey & Pontzen (2018) filtered variance modification
double highpass_fermi_filter(double k_mpch, double k_cut_mpch) noexcept;

//! Apply Hermitian quadratic filtered-variance operator Q = W H V_W H W on finest-level overdensity field.
//! Returns the current variance <delta, Q delta> and writes Q * delta into out_q_delta (in real space).
double apply_filtered_variance_operator(const LevelField &delta_finest,
                                        const std::vector<size_t> &flagged_cells,
                                        double filter_scale_mpch,
                                        double variance_scale,
                                        LevelField &out_q_delta);

//! Core solver class operating directly on a GeneticHierarchyContext + MultiLevelField white noise.
//! Exposed independently of MUSIC2's I/O / RNG plugins for clean C++ unit testing.
class GeneticSolver
{
public:
  const GeneticHierarchyContext &ctx;
  const std::map<std::string, FlaggedRegion> &regions;
  double overdensity_scale = 1.0; //!< 1.0 at zstart, or 1/D+(zstart) when linear_z0 = yes
  int variance_init_steps = 10;
  double variance_precision = 0.001;
  int variance_max_steps = 200;

  GeneticSolver(const GeneticHierarchyContext &context,
                const std::map<std::string, FlaggedRegion> &flagged_regions,
                double overdensity_scale_in = 1.0,
                int variance_steps_in = 10,
                double variance_prec_in = 0.001);

  //! Evaluate any linear or quadratic observable on the current white-noise hierarchy
  double evaluate_observable(const MultiLevelField &wnoise,
                             const std::string &region_name,
                             QuantityType q,
                             double filter_scale_mpch = -1.0) const;

  //! Apply all linear and quadratic modifications in-place to wnoise and return full summary
  SolveSummary solve(MultiLevelField &wnoise,
                     const std::vector<ModificationSpec> &mods,
                     const std::vector<DiagnosticSpec> &diagnostics = {}) const;
};

//! High-level driver that integrates GeneticSolver into MUSIC2's main pipeline
class ModificationManager
{
public:
  ModificationManager(const config_file &cf,
                      const cosmology::calculator &cosmo_calc,
                      const refinement_hierarchy &rh_TF,
                      const refinement_hierarchy &rh_Poisson);

  //! Load white noise from rand, apply genetic modifications, log summary, and store modified noise overrides
  void apply(noise_generator &rand);

  const SolveSummary &last_summary() const noexcept { return summary_; }

private:
  const config_file &cf_;
  const cosmology::calculator &cosmo_calc_;
  const refinement_hierarchy &rh_TF_;
  const refinement_hierarchy &rh_Poisson_;
  unsigned levelmin_TF_ = 0;
  unsigned levelmax_ = 0;
  UnitMode units_ = UnitMode::Default;
  bool linear_z0_ = false;
  bool dry_run_ = false;
  tf_type species_tf_ = delta_matter;
  int variance_steps_ = 10;
  double variance_precision_ = 0.001;

  std::unique_ptr<GeneticHierarchyContext> ctx_;
  std::map<std::string, FlaggedRegion> regions_;
  std::vector<ModificationSpec> mods_;
  std::vector<DiagnosticSpec> diagnostics_;
  SolveSummary summary_;

  void parse_config();
  void print_summary() const;
};

} // namespace genetic
