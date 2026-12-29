// This file is part of MUSIC2
// A software package to generate ICs for cosmological simulations
//
// Genetic modification observables (linear & quadratic filtered variance)
// and ModificationManager orchestration.

#include "genetic_modifications.hh"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>

#include "logger.hh"
#include "physical_constants.hh"

namespace genetic
{

namespace
{

std::string to_lower(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

std::string trim_str(const std::string &s)
{
  const size_t first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos)
    return "";
  const size_t last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

inline SpectralOperator velocity_operator_for_axis(int dir) noexcept
{
  if (dir == 0)
    return SpectralOperator::VelocityX;
  if (dir == 1)
    return SpectralOperator::VelocityY;
  return SpectralOperator::VelocityZ;
}

//! Parse comma-separated [genetic]/calculate entries: "quantity@region" or "variance(scale)@region"
std::vector<DiagnosticSpec> parse_calculate_list(const std::string &raw,
                                                 UnitMode units,
                                                 double boxlength)
{
  std::vector<DiagnosticSpec> result;
  std::stringstream ss(raw);
  std::string item;
  while (std::getline(ss, item, ','))
  {
    item = trim_str(item);
    if (item.empty())
      continue;
    const size_t at = item.find('@');
    if (at == std::string::npos || at == 0 || at + 1 >= item.size())
      throw std::runtime_error("Malformed [genetic]/calculate entry '" + item +
                               "' (expected 'quantity@region' or 'variance(scale)@region')");

    std::string qpart = trim_str(item.substr(0, at));
    const std::string rname = trim_str(item.substr(at + 1));

    DiagnosticSpec ds;
    ds.region_name = rname;
    const size_t lp = qpart.find('(');
    if (lp != std::string::npos)
    {
      const size_t rp = qpart.find(')', lp);
      if (rp == std::string::npos)
        throw std::runtime_error("Unclosed parenthesis in [genetic]/calculate entry '" + item + "'");
      const double scale_val = std::stod(trim_str(qpart.substr(lp + 1, rp - lp - 1)));
      ds.filtering_scale_mpch = convert_size_to_mpch(scale_val, units, boxlength);
      qpart = trim_str(qpart.substr(0, lp));
    }
    ds.quantity = parse_quantity_type(qpart);
    if (ds.quantity == QuantityType::Variance && ds.filtering_scale_mpch <= 0.0)
      throw std::runtime_error("[genetic]/calculate variance entry '" + item +
                               "' must specify a positive filtering scale as variance(scale)@region");
    result.push_back(ds);
  }
  return result;
}

//! Zero out all real-space cells NOT in the sorted `flagged_cells` list
void apply_window_mask(LevelField &field, const std::vector<size_t> &flagged_cells)
{
  assert(!field.is_fourier);
  const LevelGeometry &g = *field.geom;
  std::vector<real_t> masked(field.data.size(), static_cast<real_t>(0.0));
  for (size_t idx : flagged_cells)
  {
    size_t i = 0, j = 0, k = 0;
    g.coords_from_linear_index(idx, i, j, k);
    const size_t q = (i * g.ny + j) * g.nzp + k;
    masked[q] = field.data[q];
  }
  field.data.swap(masked);
}

} // namespace

// ============================================================================
// Parsing & Metadata Helpers
// ============================================================================

QuantityType parse_quantity_type(const std::string &str)
{
  const std::string low = to_lower(trim_str(str));
  if (low == "overdensity" || low == "delta")
    return QuantityType::Overdensity;
  if (low == "potential" || low == "phi")
    return QuantityType::Potential;
  if (low == "vx")
    return QuantityType::Vx;
  if (low == "vy")
    return QuantityType::Vy;
  if (low == "vz")
    return QuantityType::Vz;
  if (low == "lx")
    return QuantityType::Lx;
  if (low == "ly")
    return QuantityType::Ly;
  if (low == "lz")
    return QuantityType::Lz;
  if (low == "variance")
    return QuantityType::Variance;
  throw std::runtime_error("Unknown genetic modification quantity '" + str +
                           "' (expected overdensity, potential, vx, vy, vz, Lx, Ly, Lz, or variance)");
}

std::string quantity_to_string(QuantityType q)
{
  switch (q)
  {
  case QuantityType::Overdensity: return "overdensity";
  case QuantityType::Potential: return "potential";
  case QuantityType::Vx: return "vx";
  case QuantityType::Vy: return "vy";
  case QuantityType::Vz: return "vz";
  case QuantityType::Lx: return "Lx";
  case QuantityType::Ly: return "Ly";
  case QuantityType::Lz: return "Lz";
  case QuantityType::Variance: return "variance";
  }
  return "unknown";
}

std::string quantity_units_string(QuantityType q, bool linear_z0)
{
  switch (q)
  {
  case QuantityType::Overdensity: return linear_z0 ? "[lin z=0]" : "[zstart]";
  case QuantityType::Potential: return "[Phi/c^2]";
  case QuantityType::Vx:
  case QuantityType::Vy:
  case QuantityType::Vz: return "[km/s]";
  case QuantityType::Lx:
  case QuantityType::Ly:
  case QuantityType::Lz: return "[Mpc/h km/s]";
  case QuantityType::Variance: return linear_z0 ? "[lin z=0]" : "[zstart]";
  }
  return "";
}

bool is_quadratic_quantity(QuantityType q) noexcept
{
  return q == QuantityType::Variance;
}

bool is_angular_momentum_quantity(QuantityType q) noexcept
{
  return q == QuantityType::Lx || q == QuantityType::Ly || q == QuantityType::Lz;
}

SpectralOperator spectral_operator_for_quantity(QuantityType q) noexcept
{
  switch (q)
  {
  case QuantityType::Overdensity:
  case QuantityType::Variance:
    return SpectralOperator::Identity;
  case QuantityType::Potential:
    return SpectralOperator::Potential;
  case QuantityType::Vx:
    return SpectralOperator::VelocityX;
  case QuantityType::Vy:
    return SpectralOperator::VelocityY;
  case QuantityType::Vz:
    return SpectralOperator::VelocityZ;
  case QuantityType::Lx:
  case QuantityType::Ly:
  case QuantityType::Lz:
    // Angular momentum combines two velocity components; handled via build_angular_momentum_covectors
    return SpectralOperator::VelocityX;
  }
  return SpectralOperator::Identity;
}

TargetType parse_target_type(const std::string &str)
{
  const std::string low = to_lower(trim_str(str));
  if (low == "relative" || low == "rel")
    return TargetType::Relative;
  if (low == "absolute" || low == "abs")
    return TargetType::Absolute;
  throw std::runtime_error("Unknown genetic modification target type '" + str + "' (expected relative or absolute)");
}

std::vector<ModificationSpec> parse_genetic_modifications(const config_file &cf,
                                                          UnitMode units,
                                                          double boxlength)
{
  static const std::set<std::string> valid_global_keys = {
      "enabled", "dry_run", "units", "linear_z0", "species",
      "variance_steps", "variance_precision", "calculate"};
  static const std::set<std::string> valid_mod_subkeys = {
      "region", "quantity", "type", "target", "filtering_scale"};

  std::set<size_t> mod_indices;
  for (const std::string &key : cf.get_keys_in_section("genetic"))
  {
    if (key.compare(0, 4, "mod[") == 0)
    {
      const size_t rb = key.find("].");
      if (rb == std::string::npos || rb <= 4 || rb + 2 >= key.size())
        throw std::runtime_error("Malformed [genetic] modification key: '" + key + "'");
      const std::string idx_str = key.substr(4, rb - 4);
      if (idx_str.empty() || !std::all_of(idx_str.begin(), idx_str.end(),
                                          [](unsigned char c) { return std::isdigit(c) != 0; }))
        throw std::runtime_error("Non-negative integer modification index required in [genetic]/" + key);
      const size_t idx = std::stoull(idx_str);
      const std::string subkey = key.substr(rb + 2);
      if (valid_mod_subkeys.find(subkey) == valid_mod_subkeys.end())
        throw std::runtime_error("Unknown [genetic] modification key: '" + key + "'");
      mod_indices.insert(idx);
    }
    else if (key.compare(0, 7, "region[") != 0 && valid_global_keys.find(key) == valid_global_keys.end())
    {
      throw std::runtime_error("Unknown [genetic] configuration key: '" + key + "'");
    }
  }

  std::vector<ModificationSpec> mods;
  mods.reserve(mod_indices.size());
  for (size_t i : mod_indices)
  {
    const std::string prefix = "mod[" + std::to_string(i) + "].";
    ModificationSpec ms;
    ms.index = i;
    ms.region_name = trim_str(cf.get_value<std::string>("genetic", prefix + "region"));
    ms.quantity = parse_quantity_type(cf.get_value<std::string>("genetic", prefix + "quantity"));
    ms.target_type = parse_target_type(cf.get_value<std::string>("genetic", prefix + "type"));
    ms.target_value = cf.get_value<double>("genetic", prefix + "target");
    if (cf.contains_key("genetic", prefix + "filtering_scale"))
    {
      ms.filtering_scale_mpch = convert_size_to_mpch(cf.get_value<double>("genetic", prefix + "filtering_scale"),
                                                     units, boxlength);
    }
    mods.push_back(ms);
  }
  return mods;
}

// ============================================================================
// Observable Operators
// ============================================================================

LevelField build_linear_localization_covector(const LevelGeometry &finest_geom,
                                              const FlaggedRegion &region,
                                              size_t finest_level_idx,
                                              QuantityType q,
                                              double linear_scale)
{
  const auto &cells = region.flagged_cells[finest_level_idx];
  if (cells.empty())
    throw std::runtime_error("Region '" + region.name + "' has no flagged cells on the finest level");

  LevelField cov(finest_geom);
  cov.zero();
  const double inv_n = 1.0 / static_cast<double>(cells.size());

  switch (q)
  {
  case QuantityType::Overdensity:
  {
    const double w = inv_n * linear_scale;
    for (size_t idx : cells)
    {
      size_t ix = 0, iy = 0, iz = 0;
      finest_geom.coords_from_linear_index(idx, ix, iy, iz);
      cov.real_at(ix, iy, iz) += static_cast<real_t>(w);
    }
    break;
  }
  case QuantityType::Potential:
  case QuantityType::Vx:
  case QuantityType::Vy:
  case QuantityType::Vz:
  {
    for (size_t idx : cells)
    {
      size_t ix = 0, iy = 0, iz = 0;
      finest_geom.coords_from_linear_index(idx, ix, iy, iz);
      cov.real_at(ix, iy, iz) += static_cast<real_t>(inv_n);
    }
    break;
  }
  case QuantityType::Lx:
  case QuantityType::Ly:
  case QuantityType::Lz:
    throw std::runtime_error("Internal error: build_linear_localization_covector called for angular momentum; use build_angular_momentum_covectors");
  case QuantityType::Variance:
    throw std::runtime_error("Internal error: build_linear_localization_covector called for quadratic quantity Variance");
  }

  return cov;
}

void build_angular_momentum_covectors(const LevelGeometry &finest_geom,
                                      const FlaggedRegion &region,
                                      size_t finest_level_idx,
                                      QuantityType q,
                                      LevelField &cov_pos,
                                      SpectralOperator &op_pos,
                                      LevelField &cov_neg,
                                      SpectralOperator &op_neg)
{
  if (!is_angular_momentum_quantity(q))
    throw std::runtime_error("Internal error: build_angular_momentum_covectors called for non-angular-momentum quantity");

  const auto &cells = region.flagged_cells[finest_level_idx];
  if (cells.empty())
    throw std::runtime_error("Region '" + region.name + "' has no flagged cells on the finest level");

  const int dir = (q == QuantityType::Lx) ? 0 : ((q == QuantityType::Ly) ? 1 : 2);
  const int dir1 = (dir + 1) % 3;
  const int dir2 = (dir + 2) % 3;
  op_pos = velocity_operator_for_axis(dir2);
  op_neg = velocity_operator_for_axis(dir1);

  cov_pos = LevelField(finest_geom);
  cov_neg = LevelField(finest_geom);
  cov_pos.zero();
  cov_neg.zero();

  const double inv_n = 1.0 / static_cast<double>(cells.size());
  const auto qcenter = region.wrapped_centroid_mpch(finest_level_idx, finest_geom);

  for (size_t idx : cells)
  {
    size_t ix = 0, iy = 0, iz = 0;
    finest_geom.coords_from_linear_index(idx, ix, iy, iz);
    const auto qpos = finest_geom.cell_center_mpch_unshifted(ix, iy, iz);
    const double dq1 = finest_geom.wrapped_delta_mpch(qpos[dir1], qcenter[dir1]);
    const double dq2 = finest_geom.wrapped_delta_mpch(qpos[dir2], qcenter[dir2]);

    // L_dir = < dq_{dir+1} * v_{dir+2} - dq_{dir+2} * v_{dir+1} >
    cov_pos.real_at(ix, iy, iz) += static_cast<real_t>(+dq1 * inv_n);
    cov_neg.real_at(ix, iy, iz) += static_cast<real_t>(-dq2 * inv_n);
  }
}

double highpass_fermi_filter(double k_mpch, double k_cut_mpch) noexcept
{
  const double temperature = 0.1 * k_cut_mpch;
  const double arg = (k_mpch - k_cut_mpch) / temperature;
  // Numerically stable evaluation of 1 - 1 / (1 + exp(arg)) = 1 / (1 + exp(-arg))
  if (arg > 60.0)
    return 1.0;
  if (arg < -60.0)
    return 0.0;
  return 1.0 / (1.0 + std::exp(-arg));
}

double apply_filtered_variance_operator(const LevelField &delta_finest,
                                        const std::vector<size_t> &flagged_cells,
                                        double filter_scale_mpch,
                                        double variance_scale,
                                        LevelField &out_q_delta)
{
  assert(delta_finest.geom != nullptr);
  if (flagged_cells.empty())
    throw std::runtime_error("Cannot compute filtered variance on an empty region");
  if (filter_scale_mpch <= 0.0)
    throw std::runtime_error("Filtered variance requires a positive filtering_scale");

  const double k_cut = 2.0 * M_PI / filter_scale_mpch;
  auto hp_filter = [k_cut](double k) { return highpass_fermi_filter(k, k_cut); };

  // 1. Copy delta_finest in real space and apply window mask W
  out_q_delta = delta_finest;
  out_q_delta.to_real();
  apply_window_mask(out_q_delta, flagged_cells);

  // 2. Apply high-pass Fermi filter H in Fourier space -> back to real space
  out_q_delta.apply_isotropic_filter(hp_filter);
  out_q_delta.to_real();

  // 3. Apply mean-subtracted variance operator V_W over flagged cells
  apply_window_mask(out_q_delta, flagged_cells);
  const LevelGeometry &g = *delta_finest.geom;
  const size_t nflag = flagged_cells.size();

  double sum = 0.0;
  for (size_t idx : flagged_cells)
  {
    size_t i = 0, j = 0, k = 0;
    g.coords_from_linear_index(idx, i, j, k);
    sum += static_cast<double>(out_q_delta.real_at(i, j, k));
  }
  const double mean = sum / static_cast<double>(nflag);

  double var = 0.0;
  const double inv_n = 1.0 / static_cast<double>(nflag);
  for (size_t idx : flagged_cells)
  {
    size_t i = 0, j = 0, k = 0;
    g.coords_from_linear_index(idx, i, j, k);
    const double d = static_cast<double>(out_q_delta.real_at(i, j, k)) - mean;
    var += d * d;
    out_q_delta.real_at(i, j, k) = static_cast<real_t>(d * inv_n * variance_scale);
  }
  var *= inv_n * variance_scale;

  // 4. Complete Hermitian operator: apply H then W
  out_q_delta.apply_isotropic_filter(hp_filter);
  out_q_delta.to_real();
  apply_window_mask(out_q_delta, flagged_cells);

  return var;
}

// ============================================================================
// GeneticSolver
// ============================================================================

GeneticSolver::GeneticSolver(const GeneticHierarchyContext &context,
                             const std::map<std::string, FlaggedRegion> &flagged_regions,
                             double overdensity_scale_in,
                             int variance_steps_in,
                             double variance_prec_in)
    : ctx(context),
      regions(flagged_regions),
      overdensity_scale(overdensity_scale_in),
      variance_init_steps(variance_steps_in),
      variance_precision(variance_prec_in)
{
}

double GeneticSolver::evaluate_observable(const MultiLevelField &wnoise,
                                          const std::string &region_name,
                                          QuantityType q,
                                          double filter_scale_mpch) const
{
  auto it = regions.find(region_name);
  if (it == regions.end())
    throw std::runtime_error("Unknown genetic region '" + region_name + "'");

  const size_t finest_idx = ctx.num_levels() - 1;

  if (q == QuantityType::Variance)
  {
    const MultiLevelField field = forward_field_from_wnoise(ctx, wnoise, SpectralOperator::Identity);
    LevelField dummy(ctx.levels[finest_idx], ctx.plan_cache);
    const double var_scale = overdensity_scale * overdensity_scale;
    return apply_filtered_variance_operator(field.levels[finest_idx],
                                            it->second.flagged_cells[finest_idx],
                                            filter_scale_mpch,
                                            var_scale,
                                            dummy);
  }
  else if (is_angular_momentum_quantity(q))
  {
    LevelField cov_pos, cov_neg;
    SpectralOperator op_pos = SpectralOperator::VelocityX;
    SpectralOperator op_neg = SpectralOperator::VelocityY;
    build_angular_momentum_covectors(ctx.levels[finest_idx], it->second, finest_idx, q,
                                     cov_pos, op_pos, cov_neg, op_neg);
    const MultiLevelField f_pos = forward_field_from_wnoise(ctx, wnoise, op_pos);
    const MultiLevelField f_neg = forward_field_from_wnoise(ctx, wnoise, op_neg);
    return cov_pos.inner_product(f_pos.levels[finest_idx]) +
           cov_neg.inner_product(f_neg.levels[finest_idx]);
  }
  else
  {
    const SpectralOperator op = spectral_operator_for_quantity(q);
    const MultiLevelField field = forward_field_from_wnoise(ctx, wnoise, op);
    const double lin_scale = (q == QuantityType::Overdensity) ? overdensity_scale : 1.0;
    const LevelField loc_cov = build_linear_localization_covector(ctx.levels[finest_idx],
                                                                  it->second,
                                                                  finest_idx,
                                                                  q,
                                                                  lin_scale);
    return loc_cov.inner_product(field.levels[finest_idx]);
  }
}

SolveSummary GeneticSolver::solve(MultiLevelField &wnoise,
                                  const std::vector<ModificationSpec> &mods,
                                  const std::vector<DiagnosticSpec> &diagnostics) const
{
  SolveSummary summary;
  summary.num_dof = ctx.num_dof();
  summary.chi2_base_before = wnoise.levels[0].norm2();

  const size_t finest_idx = ctx.num_levels() - 1;

  // Validate all regions and filter scales upfront
  for (const auto &m : mods)
  {
    auto it = regions.find(m.region_name);
    if (it == regions.end())
      throw std::runtime_error("mod[" + std::to_string(m.index) + "] references unknown region '" + m.region_name + "'");

    if (m.quantity == QuantityType::Variance)
    {
      if (m.filtering_scale_mpch <= 0.0)
        throw std::runtime_error("mod[" + std::to_string(m.index) + "] variance modification requires positive filtering_scale");
      const double dx_fine = ctx.levels[finest_idx].dx;
      if (m.filtering_scale_mpch < dx_fine)
        throw std::runtime_error("mod[" + std::to_string(m.index) + "] filtering_scale (" +
                                 std::to_string(m.filtering_scale_mpch) + " Mpc/h) is smaller than finest cell size (" +
                                 std::to_string(dx_fine) + " Mpc/h)");
      const double extent = it->second.approximate_extent_mpch(finest_idx, ctx.levels[finest_idx]);
      if (m.filtering_scale_mpch > extent)
      {
        music::wlog << "WARNING [genetic]: mod[" << m.index << "] filtering_scale (" << m.filtering_scale_mpch
                    << " Mpc/h) exceeds approximate extent (" << extent << " Mpc/h) of region '"
                    << m.region_name << "'." << std::endl;
      }
    }
  }
  for (const auto &d : diagnostics)
  {
    if (regions.find(d.region_name) == regions.end())
      throw std::runtime_error("[genetic]/calculate references unknown region '" + d.region_name + "'");
  }

  // Evaluate baseline diagnostics
  std::vector<double> diag_before(diagnostics.size(), 0.0);
  for (size_t i = 0; i < diagnostics.size(); ++i)
  {
    diag_before[i] = evaluate_observable(wnoise, diagnostics[i].region_name, diagnostics[i].quantity,
                                         diagnostics[i].filtering_scale_mpch);
  }

  // Evaluate baseline values for all modifications and split into linear vs. quadratic
  summary.mod_results.resize(mods.size());
  std::vector<size_t> lin_indices;
  std::vector<size_t> quad_indices;

  for (size_t i = 0; i < mods.size(); ++i)
  {
    const double before = evaluate_observable(wnoise, mods[i].region_name, mods[i].quantity,
                                              mods[i].filtering_scale_mpch);
    const double resolved = (mods[i].target_type == TargetType::Relative)
                                ? (mods[i].target_value * before)
                                : mods[i].target_value;

    if (mods[i].quantity == QuantityType::Variance && resolved < 0.0)
      throw std::runtime_error("mod[" + std::to_string(mods[i].index) + "] resolved variance target must be non-negative");

    summary.mod_results[i].spec = mods[i];
    summary.mod_results[i].before_value = before;
    summary.mod_results[i].target_resolved = resolved;

    if (is_quadratic_quantity(mods[i].quantity))
      quad_indices.push_back(i);
    else
      lin_indices.push_back(i);
  }

  // --------------------------------------------------------------------------
  // Phase 1: Simultaneous Linear Modifications via Modified Gram-Schmidt
  // --------------------------------------------------------------------------
  const size_t nlin = lin_indices.size();
  std::vector<MultiLevelField> ortho_basis;
  ortho_basis.reserve(nlin);
  std::vector<double> y_ortho(nlin, 0.0);
  std::vector<double> d_ortho(nlin, 0.0);

  constexpr bool is_single = (sizeof(real_t) == sizeof(float));
  constexpr double mgs_rel_tol = is_single ? 1e-5 : 1e-12;
  constexpr double grad_zero_tol = is_single ? 1e-7 : 1e-15;
  constexpr double var_abs_floor = is_single ? 1e-7 : 1e-15;

  for (size_t a = 0; a < nlin; ++a)
  {
    const size_t mi = lin_indices[a];
    const auto &ms = mods[mi];
    const auto &reg = regions.at(ms.region_name);
    const double lin_scale = (ms.quantity == QuantityType::Overdensity) ? overdensity_scale : 1.0;

    MultiLevelField c_u(ctx);
    if (is_angular_momentum_quantity(ms.quantity))
    {
      LevelField cov_pos, cov_neg;
      SpectralOperator op_pos = SpectralOperator::VelocityX;
      SpectralOperator op_neg = SpectralOperator::VelocityY;
      build_angular_momentum_covectors(ctx.levels[finest_idx], reg, finest_idx, ms.quantity,
                                       cov_pos, op_pos, cov_neg, op_neg);
      cov_pos.plan_cache = ctx.plan_cache;
      cov_neg.plan_cache = ctx.plan_cache;
      c_u = adjoint_finest_covector_to_independent_wnoise(ctx, cov_pos, op_pos);
      const MultiLevelField c_u_neg = adjoint_finest_covector_to_independent_wnoise(ctx, cov_neg, op_neg);
      c_u.add_scaled(c_u_neg, 1.0);
    }
    else
    {
      LevelField loc_cov = build_linear_localization_covector(ctx.levels[finest_idx], reg, finest_idx,
                                                              ms.quantity, lin_scale);
      loc_cov.plan_cache = ctx.plan_cache;
      c_u = adjoint_finest_covector_to_independent_wnoise(ctx, loc_cov,
                                                          spectral_operator_for_quantity(ms.quantity));
    }

    const double orig_norm = std::sqrt(c_u.norm2());
    double y_cur = summary.mod_results[mi].before_value;
    double d_cur = summary.mod_results[mi].target_resolved;

    // Modified Gram-Schmidt against previously orthonormalized covectors
    for (size_t b = 0; b < a; ++b)
    {
      const double proj = c_u.inner_product(ortho_basis[b]);
      c_u.add_scaled(ortho_basis[b], -proj);
      y_cur -= proj * y_ortho[b];
      d_cur -= proj * d_ortho[b];
    }

    const double norm = std::sqrt(c_u.norm2());
    if (orig_norm == 0.0 || norm <= mgs_rel_tol * orig_norm)
    {
      throw std::runtime_error("Linear modification mod[" + std::to_string(ms.index) + "] (" +
                               quantity_to_string(ms.quantity) + " on '" + ms.region_name +
                               "') is degenerate or linearly dependent on preceding constraints");
    }

    c_u.scale(1.0 / norm);
    y_ortho[a] = y_cur / norm;
    d_ortho[a] = d_cur / norm;
    ortho_basis.push_back(std::move(c_u));
  }

  if (nlin > 0)
  {
    MultiLevelField du_lin(ctx);
    du_lin.zero();
    du_lin.to_fourier();

    double dchi2 = 0.0;
    for (size_t a = 0; a < nlin; ++a)
    {
      const double step = d_ortho[a] - y_ortho[a];
      du_lin.add_scaled(ortho_basis[a], step);
      dchi2 += d_ortho[a] * d_ortho[a] - y_ortho[a] * y_ortho[a];
    }
    summary.delta_chi2_linear = dchi2;
    apply_independent_update_to_wnoise(ctx, du_lin, wnoise);
  }

  // --------------------------------------------------------------------------
  // Phase 2: Iterative Quadratic Variance Modifications (Rey & Pontzen 2018)
  // --------------------------------------------------------------------------
  const double var_scale = overdensity_scale * overdensity_scale;

  auto run_quad_iterations = [&](MultiLevelField &field_w,
                                 const ModificationSpec &ms,
                                 double target_var,
                                 int n_steps,
                                 double &dchi2_accum) -> double
  {
    const auto &flagged = regions.at(ms.region_name).flagged_cells[finest_idx];
    const double start_var = evaluate_observable(field_w, ms.region_name, QuantityType::Variance, ms.filtering_scale_mpch);
    dchi2_accum = 0.0;

    for (int step = 0; step < n_steps; ++step)
    {
      const double next_target = start_var + (target_var - start_var) * static_cast<double>(step + 1) / static_cast<double>(n_steps);

      const MultiLevelField delta_hier = forward_field_from_wnoise(ctx, field_w, SpectralOperator::Identity);
      LevelField q_delta(ctx.levels[finest_idx], ctx.plan_cache);
      const double cur_var = apply_filtered_variance_operator(delta_hier.levels[finest_idx],
                                                              flagged,
                                                              ms.filtering_scale_mpch,
                                                              var_scale,
                                                              q_delta);

      // Gradient covector q = F^T(Q delta) in independent white-noise space
      MultiLevelField q_u = adjoint_finest_covector_to_independent_wnoise(ctx, q_delta, SpectralOperator::Identity);

      // Orthogonalize q_u against all linear constraints {e_a}, tracking <u, q_perp> exactly
      double u_dot_q_perp = cur_var;
      for (size_t a = 0; a < nlin; ++a)
      {
        const double proj = q_u.inner_product(ortho_basis[a]);
        q_u.add_scaled(ortho_basis[a], -proj);
        u_dot_q_perp -= proj * d_ortho[a];
      }

      const double norm_perp = std::sqrt(q_u.norm2());
      if (norm_perp < grad_zero_tol)
        throw std::runtime_error("Quadratic variance gradient on mod[" + std::to_string(ms.index) +
                                 "] is zero or completely constrained by linear modifications");

      q_u.scale(1.0 / norm_perp);
      const double u_dot_qhat = u_dot_q_perp / norm_perp;

      // Exact first-order step along orthogonal complement: dV = 2 * lambda * ||q_perp||
      const double lambda = 0.5 * (next_target - cur_var) / norm_perp;
      q_u.scale(lambda);
      apply_independent_update_to_wnoise(ctx, q_u, field_w);

      dchi2_accum += 2.0 * lambda * u_dot_qhat + lambda * lambda;
    }

    return evaluate_observable(field_w, ms.region_name, QuantityType::Variance, ms.filtering_scale_mpch);
  };

  // Warn if multiple quadratic modifications overlap significantly
  if (quad_indices.size() > 1)
  {
    const MultiLevelField delta_cur = forward_field_from_wnoise(ctx, wnoise, SpectralOperator::Identity);
    std::vector<MultiLevelField> q_vecs;
    q_vecs.reserve(quad_indices.size());
    for (size_t qi : quad_indices)
    {
      const auto &ms = mods[qi];
      LevelField qd(ctx.levels[finest_idx]);
      apply_filtered_variance_operator(delta_cur.levels[finest_idx],
                                       regions.at(ms.region_name).flagged_cells[finest_idx],
                                       ms.filtering_scale_mpch, var_scale, qd);
      q_vecs.push_back(adjoint_finest_covector_to_independent_wnoise(ctx, qd, SpectralOperator::Identity));
    }
    for (size_t i = 0; i < q_vecs.size(); ++i)
      for (size_t j = 0; j < i; ++j)
      {
        const double denom = std::sqrt(q_vecs[i].norm2() * q_vecs[j].norm2());
        const double overlap = (denom > 0.0) ? std::fabs(q_vecs[i].inner_product(q_vecs[j])) / denom : 0.0;
        if (overlap > 0.01)
        {
          music::wlog << "WARNING [genetic]: quadratic modifications mod[" << mods[quad_indices[j]].index
                      << "] and mod[" << mods[quad_indices[i]].index << "] have normalized gradient overlap "
                      << overlap << " (> 0.01); sequential application may perturb the earlier variance." << std::endl;
        }
      }
  }

  double total_quad_dchi2 = 0.0;
  for (size_t qi : quad_indices)
  {
    const auto &ms = mods[qi];
    const double target_var = summary.mod_results[qi].target_resolved;
    const int init_steps = std::max(1, variance_init_steps);

    // Pilot run on a copy of wnoise to check accuracy and determine required step count
    MultiLevelField test_w = wnoise;
    double pilot_dchi2 = 0.0;
    const double achieved_pilot = run_quad_iterations(test_w, ms, target_var, init_steps, pilot_dchi2);

    const double err = std::fabs(achieved_pilot - target_var);
    const double tol = std::max(var_abs_floor, std::fabs(target_var) * variance_precision);

    if (err <= tol)
    {
      wnoise = std::move(test_w);
      total_quad_dchi2 += pilot_dchi2;
    }
    else
    {
      int req_steps = init_steps * static_cast<int>(std::ceil(std::sqrt(err / tol)));
      if (req_steps > variance_max_steps)
      {
        music::wlog << "WARNING [genetic]: mod[" << ms.index << "] requested " << req_steps
                    << " quadratic iterations; capping at " << variance_max_steps << "." << std::endl;
        req_steps = variance_max_steps;
      }
      music::ilog << "  . mod[" << ms.index << "] variance requires " << req_steps
                  << " steps to reach target precision " << variance_precision << std::endl;
      double final_dchi2 = 0.0;
      run_quad_iterations(wnoise, ms, target_var, req_steps, final_dchi2);
      total_quad_dchi2 += final_dchi2;
    }
  }
  summary.delta_chi2_quadratic = total_quad_dchi2;
  summary.delta_chi2_total = summary.delta_chi2_linear + summary.delta_chi2_quadratic;
  summary.chi2_base_after = wnoise.levels[0].norm2();

  // --------------------------------------------------------------------------
  // Phase 3: Exact Post-Modification Verification Readout
  // --------------------------------------------------------------------------
  for (size_t i = 0; i < mods.size(); ++i)
  {
    summary.mod_results[i].after_value = evaluate_observable(wnoise, mods[i].region_name,
                                                             mods[i].quantity,
                                                             mods[i].filtering_scale_mpch);
  }
  summary.diag_results.reserve(diagnostics.size());
  for (size_t i = 0; i < diagnostics.size(); ++i)
  {
    const double after = evaluate_observable(wnoise, diagnostics[i].region_name,
                                             diagnostics[i].quantity,
                                             diagnostics[i].filtering_scale_mpch);
    summary.diag_results.push_back({diagnostics[i], {diag_before[i], after}});
  }

  return summary;
}

// ============================================================================
// ModificationManager (MUSIC2 Driver Integration)
// ============================================================================

ModificationManager::ModificationManager(const config_file &cf,
                                         const cosmology::calculator &cosmo_calc,
                                         const refinement_hierarchy &rh_TF,
                                         const refinement_hierarchy &rh_Poisson)
    : cf_(cf), cosmo_calc_(cosmo_calc), rh_TF_(rh_TF), rh_Poisson_(rh_Poisson)
{
  parse_config();
}

void ModificationManager::parse_config()
{
  // Reject unsupported RNG plugins cleanly
  const std::string rng_name = cf_.get_value_safe<std::string>("random", "generator", "MUSIC");
  if (rng_name != "MUSIC")
  {
    throw std::runtime_error("Genetic modifications currently require [random] generator = MUSIC (got '" + rng_name + "')");
  }

  if (cf_.get_value_safe<bool>("setup", "fix_mode_amplitude", false) ||
      cf_.get_value_safe<bool>("setup", "flip_mode_amplitude", false))
  {
    music::wlog << "WARNING [genetic]: fix_mode_amplitude or flip_mode_amplitude is enabled in [setup]. "
                << "These post-white-noise operations will alter genetically modified targets." << std::endl;
  }

  const unsigned levelmin = cf_.get_value<unsigned>("setup", "levelmin");
  levelmin_TF_ = cf_.get_value_safe<unsigned>("setup", "levelmin_TF", levelmin);
  levelmax_ = cf_.get_value<unsigned>("setup", "levelmax");
  const double boxlength = cf_.get_value<double>("setup", "boxlength");
  const bool do_baryons = cf_.get_value_safe<bool>("setup", "baryons", false);

  units_ = parse_unit_mode(cf_.get_value_safe<std::string>("genetic", "units", "default"));
  linear_z0_ = cf_.get_value_safe<bool>("genetic", "linear_z0", false);
  dry_run_ = cf_.get_value_safe<bool>("genetic", "dry_run", false);
  variance_steps_ = cf_.get_value_safe<int>("genetic", "variance_steps", 10);
  variance_precision_ = cf_.get_value_safe<double>("genetic", "variance_precision", 0.001);

  // Species transfer function selection
  const std::string sp = to_lower(cf_.get_value_safe<std::string>("genetic", "species", "auto"));
  if (sp == "auto")
  {
    species_tf_ = (do_baryons && cosmo_calc_.transfer_function_->tf_is_distinct()) ? delta_cdm : delta_matter;
  }
  else if (sp == "matter" || sp == "total")
  {
    species_tf_ = delta_matter;
  }
  else if (sp == "cdm" || sp == "dm")
  {
    species_tf_ = delta_cdm;
  }
  else if (sp == "baryon" || sp == "baryons" || sp == "gas")
  {
    species_tf_ = delta_baryon;
  }
  else
  {
    throw std::runtime_error("Unknown [genetic] species = '" + sp + "' (expected auto, matter, cdm, or baryon)");
  }

  // Cosmological constants matching MUSIC2's main.cc
  const double zstart = cf_.get_value<double>("setup", "zstart");
  const double astart = 1.0 / (1.0 + zstart);
  const double omega_m = cf_.get_value<double>("cosmology", "Omega_m");
  const double c_kms = phys_const::c_SI * 1e-3; // km/s
  const double pot_prefac = 1.5 * omega_m / astart * (100.0 / c_kms) * (100.0 / c_kms);
  const double vfact = cosmo_calc_.get_vfact(astart);

  const double pnorm = cf_.get_value<double>("cosmology", "pnorm");
  const double sqrtpnorm = std::sqrt(pnorm);
  const double nspec = cosmo_calc_.cosmo_param_["n_s"];
  const transfer_function_plugin *ptf = cosmo_calc_.transfer_function_.get();
  const double vfact_eff = (ptf->tf_velocity_units() && do_baryons) ? 1.0 : vfact;
  const tf_type sp_tf = species_tf_;
  tf_type vel_sp_tf = sp_tf;
  if (ptf->tf_has_velocities())
  {
    if (sp_tf == delta_cdm)
      vel_sp_tf = theta_cdm;
    else if (sp_tf == delta_baryon)
      vel_sp_tf = theta_baryon;
    else
      vel_sp_tf = theta_matter;
  }

  auto tf_func = [ptf, sqrtpnorm, nspec, sp_tf](double k_mpch) -> double
  {
    if (k_mpch <= 0.0)
      return 0.0;
    return sqrtpnorm * std::pow(k_mpch, 0.5 * nspec) * ptf->compute(k_mpch, sp_tf);
  };
  auto vel_tf_func = [ptf, sqrtpnorm, nspec, vel_sp_tf](double k_mpch) -> double
  {
    if (k_mpch <= 0.0)
      return 0.0;
    return sqrtpnorm * std::pow(k_mpch, 0.5 * nspec) * ptf->compute(k_mpch, vel_sp_tf);
  };

  auto level_geoms = build_level_geometries(rh_TF_, levelmin_TF_, boxlength, &rh_Poisson_);
  ctx_ = std::make_unique<GeneticHierarchyContext>(std::move(level_geoms), tf_func, pot_prefac, vfact_eff, vel_tf_func);

  // Parse and build flagged regions (physical vfact is used for 6-column point-file back-drifting)
  auto region_specs = parse_genetic_regions(cf_, units_, boxlength);
  for (const auto &kv : region_specs)
  {
    regions_[kv.first] = FlaggedRegion::build(kv.second, ctx_->levels, units_, vfact);
  }

  // Parse optional read-only calculate diagnostics
  if (cf_.contains_key("genetic", "calculate"))
  {
    diagnostics_ = parse_calculate_list(cf_.get_value<std::string>("genetic", "calculate"), units_, boxlength);
  }

  // Parse and strictly validate all [genetic] global keys and indexed mod[<idx>].* entries
  mods_ = parse_genetic_modifications(cf_, units_, boxlength);

  // Warn if [setup] zero_zoom_velocity = yes is active alongside velocity modifications
  if (cf_.get_value_safe<bool>("setup", "zero_zoom_velocity", false))
  {
    const bool has_vel_mod = std::any_of(mods_.begin(), mods_.end(), [](const ModificationSpec &ms) {
      return ms.quantity == QuantityType::Vx || ms.quantity == QuantityType::Vy || ms.quantity == QuantityType::Vz;
    });
    if (has_vel_mod)
    {
      music::wlog << "WARNING [genetic]: [setup] zero_zoom_velocity = yes is enabled alongside velocity "
                  << "modifications (vx/vy/vz); MUSIC2 subtracts the finest-grid mean velocity after "
                  << "genetic modification, which will shift realized velocity targets." << std::endl;
    }
  }
}

void ModificationManager::apply(noise_generator &rand)
{
  music::ilog << "===============================================================================" << std::endl;
  music::ilog << "   APPLYING GENETIC MODIFICATIONS" << std::endl;
  music::ilog << "-------------------------------------------------------------------------------" << std::endl;

  for (const auto &kv : regions_)
  {
    const size_t finest_idx = ctx_->num_levels() - 1;
    const auto c = kv.second.wrapped_centroid_mpch(finest_idx, ctx_->levels[finest_idx]);
    music::ilog << " - Region '" << kv.first << "': " << kv.second.count(finest_idx)
                << " cells flagged on level " << ctx_->levels[finest_idx].level
                << ", centroid = (" << std::fixed << std::setprecision(3)
                << c[0] << ", " << c[1] << ", " << c[2] << ") Mpc/h" << std::defaultfloat << std::endl;
  }

  // Load unmodified white noise across levels levelmin_TF .. levelmax
  MultiLevelField wnoise(*ctx_);
  for (size_t m = 0; m < ctx_->num_levels(); ++m)
  {
    const LevelGeometry &g = ctx_->levels[m];
    if (g.is_periodic)
    {
      DensityGrid<real_t> grid(static_cast<unsigned>(g.nx), static_cast<unsigned>(g.ny), static_cast<unsigned>(g.nz));
      rand.load(grid, static_cast<int>(g.level));
      wnoise.levels[m].copy_from_density_grid(grid);
    }
    else
    {
      const unsigned sx = static_cast<unsigned>(g.nx - 2 * g.pad_x);
      const unsigned sy = static_cast<unsigned>(g.ny - 2 * g.pad_y);
      const unsigned sz = static_cast<unsigned>(g.nz - 2 * g.pad_z);
      PaddedDensitySubGrid<real_t> grid(g.ox_rel, g.oy_rel, g.oz_rel, sx, sy, sz,
                                        static_cast<unsigned>(g.pad_x),
                                        static_cast<unsigned>(g.pad_y),
                                        static_cast<unsigned>(g.pad_z));
      rand.load(grid, static_cast<int>(g.level));
      wnoise.levels[m].copy_from_density_grid(grid);
    }
  }

  const double zstart = cf_.get_value<double>("setup", "zstart");
  const double astart = 1.0 / (1.0 + zstart);
  const double dplus_start = cosmo_calc_.get_growth_factor(astart);
  const double od_scale = linear_z0_ ? (1.0 / dplus_start) : 1.0;

  GeneticSolver solver(*ctx_, regions_, od_scale, variance_steps_, variance_precision_);
  summary_ = solver.solve(wnoise, mods_, diagnostics_);

  print_summary();

  if (dry_run_)
  {
    music::ilog << " - [genetic] dry_run = yes: skipping Poisson/LPT solves and IC output." << std::endl;
    return;
  }

  // Store modified white noise into rand's override cache so all downstream GenerateDensityHierarchy calls use it
  wnoise.to_real();
  for (size_t m = 0; m < ctx_->num_levels(); ++m)
  {
    const LevelGeometry &g = ctx_->levels[m];
    if (g.is_periodic)
    {
      DensityGrid<real_t> grid(static_cast<unsigned>(g.nx), static_cast<unsigned>(g.ny), static_cast<unsigned>(g.nz));
      wnoise.levels[m].copy_to_density_grid(grid);
      rand.set_noise_override(static_cast<int>(g.level), grid);
    }
    else
    {
      const unsigned sx = static_cast<unsigned>(g.nx - 2 * g.pad_x);
      const unsigned sy = static_cast<unsigned>(g.ny - 2 * g.pad_y);
      const unsigned sz = static_cast<unsigned>(g.nz - 2 * g.pad_z);
      PaddedDensitySubGrid<real_t> grid(g.ox_rel, g.oy_rel, g.oz_rel, sx, sy, sz,
                                        static_cast<unsigned>(g.pad_x),
                                        static_cast<unsigned>(g.pad_y),
                                        static_cast<unsigned>(g.pad_z));
      wnoise.levels[m].copy_to_density_grid(grid);
      rand.set_noise_override(static_cast<int>(g.level), grid);
    }
  }
}

void ModificationManager::print_summary() const
{
  music::ilog << "-------------------------------------------------------------------------------" << std::endl;
  if (!summary_.mod_results.empty())
  {
    music::ilog << " Genetic modification summary:" << std::endl;
    for (const auto &r : summary_.mod_results)
    {
      const double rel_err = (std::fabs(r.target_resolved) > 1e-15)
                                 ? std::fabs(r.after_value - r.target_resolved) / std::fabs(r.target_resolved)
                                 : std::fabs(r.after_value - r.target_resolved);
      music::ilog << "   mod[" << r.spec.index << "] "
                  << std::setw(12) << std::left << quantity_to_string(r.spec.quantity)
                  << " @" << std::setw(10) << std::left << r.spec.region_name
                  << " " << std::setw(12) << std::left << quantity_units_string(r.spec.quantity, linear_z0_)
                  << " before=" << std::setprecision(6) << r.before_value
                  << "  target=" << r.target_resolved
                  << "  after=" << r.after_value
                  << "  (err=" << std::scientific << std::setprecision(2) << rel_err << ")"
                  << std::defaultfloat << std::endl;
    }
  }

  if (!summary_.diag_results.empty())
  {
    music::ilog << " Extra diagnostics ([genetic]/calculate):" << std::endl;
    for (const auto &dr : summary_.diag_results)
    {
      music::ilog << "   calc   "
                  << std::setw(12) << std::left << quantity_to_string(dr.first.quantity)
                  << " @" << std::setw(10) << std::left << dr.first.region_name
                  << " " << std::setw(12) << std::left << quantity_units_string(dr.first.quantity, linear_z0_)
                  << " before=" << std::setprecision(6) << dr.second.first
                  << "  after=" << dr.second.second << std::defaultfloat << std::endl;
    }
  }

  music::ilog << " Chi-squared summary:" << std::endl;
  music::ilog << "   Delta chi^2 (linear)    = " << std::setprecision(6) << summary_.delta_chi2_linear << std::endl;
  music::ilog << "   Delta chi^2 (quadratic) = " << std::setprecision(6) << summary_.delta_chi2_quadratic << std::endl;
  music::ilog << "   Delta chi^2 (total)     = " << std::setprecision(6) << summary_.delta_chi2_total << std::endl;
  music::ilog << "   Base-grid chi^2         = " << summary_.chi2_base_before << " -> " << summary_.chi2_base_after
              << " (base d.o.f. = " << ctx_->levels[0].num_cells()
              << ", total hierarchy d.o.f. = " << summary_.num_dof << ")" << std::endl;
  music::ilog << "-------------------------------------------------------------------------------" << std::endl;
}

} // namespace genetic
