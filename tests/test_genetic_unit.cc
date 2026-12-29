// Unit test suite for MUSIC2 genetic modifications
// Covers unitary FFT / Parseval, exact multi-level Meyer adjoint, region parsing/flagging,
// linear Gram-Schmidt modifications & Delta chi^2, quadratic filtered variance, and error paths.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "config_file.hh"
#include "genetic_field.hh"
#include "genetic_modifications.hh"
#include "genetic_region.hh"
#include "logger.hh"

// Minimal CONFIG definitions normally provided by src/main.cc
namespace CONFIG
{
int MPI_task_rank = 0;
int MPI_task_size = 1;
bool MPI_ok = false;
bool FFTW_threads_ok = false;
int num_threads = 1;
} // namespace CONFIG

namespace
{

int g_failures = 0;

void check(bool cond, const std::string &msg, const char *file, int line)
{
  if (!cond)
  {
    ++g_failures;
    std::cerr << "FAIL [" << file << ":" << line << "]: " << msg << std::endl;
  }
}

void check_near(double a, double b, double tol, const std::string &msg, const char *file, int line)
{
  const double diff = std::fabs(a - b);
  if (!(diff <= tol))
  {
    ++g_failures;
    std::cerr << "FAIL [" << file << ":" << line << "]: " << msg
              << " (got " << a << ", expected " << b << ", |diff|=" << diff << " > tol=" << tol << ")" << std::endl;
  }
}

#define EXPECT_TRUE(cond, msg) check((cond), (msg), __FILE__, __LINE__)
#define EXPECT_NEAR(a, b, tol, msg) check_near((a), (b), (tol), (msg), __FILE__, __LINE__)
#define EXPECT_THROWS(expr, msg)                                                           \
  do                                                                                       \
  {                                                                                        \
    bool caught = false;                                                                   \
    try                                                                                    \
    {                                                                                      \
      expr;                                                                                \
    }                                                                                      \
    catch (const std::exception &)                                                         \
    {                                                                                      \
      caught = true;                                                                       \
    }                                                                                      \
    check(caught, std::string("expected exception: ") + (msg), __FILE__, __LINE__);        \
  } while (0)

genetic::LevelGeometry make_base_level(unsigned level, double boxlength, std::array<double, 3> rshift = {0.0, 0.0, 0.0})
{
  genetic::LevelGeometry g;
  g.level = level;
  g.is_periodic = true;
  const size_t n = static_cast<size_t>(1ull << level);
  g.nx = g.ny = g.nz = n;
  g.nzp = 2 * (n / 2 + 1);
  g.pad_x = g.pad_y = g.pad_z = 0;
  g.ox_abs = g.oy_abs = g.oz_abs = 0;
  g.ox_rel = g.oy_rel = g.oz_rel = 0;
  g.boxlength = boxlength;
  g.dx = boxlength / static_cast<double>(n);
  g.lx = {boxlength, boxlength, boxlength};
  g.rshift = rshift;
  return g;
}

genetic::LevelGeometry make_zoom_level(unsigned level,
                                       double boxlength,
                                       int ox_abs, int oy_abs, int oz_abs,
                                       size_t unpadded_n,
                                       size_t pad,
                                       std::array<double, 3> rshift = {0.0, 0.0, 0.0})
{
  genetic::LevelGeometry g;
  g.level = level;
  g.is_periodic = false;
  g.pad_x = g.pad_y = g.pad_z = pad;
  g.nx = g.ny = g.nz = unpadded_n + 2 * pad;
  g.nzp = 2 * (g.nz / 2 + 1);
  g.ox_abs = ox_abs;
  g.oy_abs = oy_abs;
  g.oz_abs = oz_abs;
  g.ox_rel = ox_abs / 2;
  g.oy_rel = oy_abs / 2;
  g.oz_rel = oz_abs / 2;
  g.boxlength = boxlength;
  g.dx = boxlength / static_cast<double>(1ull << level);
  g.lx = {static_cast<double>(g.nx) * g.dx,
          static_cast<double>(g.ny) * g.dx,
          static_cast<double>(g.nz) * g.dx};
  g.rshift = rshift;
  return g;
}

void fill_gaussian(genetic::LevelField &f, unsigned seed)
{
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> dist(0.0, 1.0);
  f.is_fourier = false;
  for (size_t i = 0; i < f.geom->nx; ++i)
    for (size_t j = 0; j < f.geom->ny; ++j)
      for (size_t k = 0; k < f.geom->nz; ++k)
        f.real_at(i, j, k) = static_cast<real_t>(dist(rng));
}

double synthetic_tf(double k)
{
  if (k <= 0.0)
    return 0.0;
  // Smooth LCDM-like transfer amplitude Tk(k)
  return 0.05 * std::pow(k, 0.48) / (1.0 + 0.3 * k * k);
}

// ============================================================================
// Test 1: Unitary FFT Round-Trip & Parseval Identity
// ============================================================================
void test_unitary_fft_and_parseval()
{
  std::cout << "[1/6] test_unitary_fft_and_parseval..." << std::endl;
  auto g = make_base_level(4, 32.0); // 16^3
  genetic::LevelField a(g), b(g);
  fill_gaussian(a, 101);
  fill_gaussian(b, 202);

  const double dot_real = a.inner_product(b);
  const double norm_a_real = a.norm2();

  genetic::LevelField a_copy(a);
  a.to_fourier();
  b.to_fourier();

  const double dot_k = a.inner_product(b);
  const double norm_a_k = a.norm2();

  EXPECT_NEAR(dot_k, dot_real, 1e-10 * std::fabs(dot_real) + 1e-10, "Parseval inner_product real vs Fourier");
  EXPECT_NEAR(norm_a_k, norm_a_real, 1e-10 * norm_a_real, "Parseval norm2 real vs Fourier");

  a.to_real();
  double max_err = 0.0;
  for (size_t i = 0; i < g.nx; ++i)
    for (size_t j = 0; j < g.ny; ++j)
      for (size_t k = 0; k < g.nz; ++k)
        max_err = std::max(max_err, std::fabs(static_cast<double>(a.real_at(i, j, k) - a_copy.real_at(i, j, k))));
  EXPECT_NEAR(max_err, 0.0, 1e-12, "Unitary FFT round-trip error");
}

// ============================================================================
// Test 2: Exact Multi-Level Forward / Adjoint Identity across 3 Zoom Levels
// ============================================================================
void test_multilevel_adjoint_exactness()
{
  std::cout << "[2/6] test_multilevel_adjoint_exactness..." << std::endl;
  const double boxlength = 64.0;
  // Level 4: 16^3 base; Level 5: 12^3 + 2*4=20^3 at ox_abs=10; Level 6: 12^3 + 2*4=20^3 at ox_abs=26
  std::vector<genetic::LevelGeometry> levels;
  levels.push_back(make_base_level(4, boxlength));
  levels.push_back(make_zoom_level(5, boxlength, 10, 10, 10, 12, 4));
  levels.push_back(make_zoom_level(6, boxlength, 26, 26, 26, 12, 4));

  genetic::GeneticHierarchyContext ctx(levels, synthetic_tf, 1.0e-5, 250.0);

  // Independent white-noise vector du = (du_0, du_1, du_2)
  genetic::MultiLevelField du(ctx);
  fill_gaussian(du.levels[0], 301);
  fill_gaussian(du.levels[1], 302);
  fill_gaussian(du.levels[2], 303);

  // Build w = S(du) from zero
  genetic::MultiLevelField w(ctx);
  w.zero();
  genetic::apply_independent_update_to_wnoise(ctx, du, w);

  // Random finest-level real-space covector a_finest
  genetic::LevelField a_finest(levels.back());
  fill_gaussian(a_finest, 404);

  const genetic::SpectralOperator ops[3] = {
      genetic::SpectralOperator::Identity,
      genetic::SpectralOperator::Potential,
      genetic::SpectralOperator::VelocityPot};

  for (int oi = 0; oi < 3; ++oi)
  {
    const auto op = ops[oi];
    const auto field = genetic::forward_field_from_wnoise(ctx, w, op);
    const double lhs = a_finest.inner_product(field.levels.back());

    const auto c_u = genetic::adjoint_finest_covector_to_independent_wnoise(ctx, a_finest, op);
    const double rhs = c_u.inner_product(du);

    const double scale = std::max(1.0, std::fabs(lhs));
    EXPECT_NEAR(lhs, rhs, 1e-10 * scale, "Multi-level adjoint identity <a, F(u)> == <F^T(a), u> for op " + std::to_string(oi));
  }
}

// ============================================================================
// Test 3: Region Parsing, Geometry, Wrapping, Domain Shift, & Point Files
// ============================================================================
void test_regions_geometry_wrapping_and_shifts()
{
  std::cout << "[3/6] test_regions_geometry_wrapping_and_shifts..." << std::endl;
  const double boxlength = 32.0;
  const std::array<double, 3> rshift{{-0.25, 0.125, -0.375}};
  std::vector<genetic::LevelGeometry> levels{make_base_level(4, boxlength, rshift)};

  // Write a small temporary point file (6 points forming an octahedron around (0.5, 0.5, 0.5))
  const std::string pt_fname = "/tmp/music2_test_genetic_pts.txt";
  {
    std::ofstream ofs(pt_fname);
    ofs << "0.50 0.50 0.50\n"
        << "0.62 0.50 0.50\n"
        << "0.38 0.50 0.50\n"
        << "0.50 0.62 0.50\n"
        << "0.50 0.38 0.50\n"
        << "0.50 0.50 0.62\n"
        << "0.50 0.50 0.38\n";
  }

  config_file cf;
  cf.insert_value("genetic", "region[wrap_sph].type", "sphere");
  cf.insert_value("genetic", "region[wrap_sph].center", "0.01, 0.99, 0.50");
  cf.insert_value("genetic", "region[wrap_sph].radius", "5.0");

  cf.insert_value("genetic", "region[ell].type", "ellipsoid");
  cf.insert_value("genetic", "region[ell].center", "0.5, 0.5, 0.5");
  cf.insert_value("genetic", "region[ell].semi_axes", "6.0, 4.0, 3.0");

  cf.insert_value("genetic", "region[box].type", "cube");
  cf.insert_value("genetic", "region[box].center", "0.5, 0.5, 0.5");
  cf.insert_value("genetic", "region[box].side", "8.0");
  cf.insert_value("genetic", "region[box].expand_cells", "1");

  cf.insert_value("genetic", "region[one].type", "nearest");
  cf.insert_value("genetic", "region[one].center", "0.25, 0.75, 0.50");

  cf.insert_value("genetic", "region[pts_c].type", "point_file");
  cf.insert_value("genetic", "region[pts_c].file", pt_fname);
  cf.insert_value("genetic", "region[pts_c].mode", "cells");

  cf.insert_value("genetic", "region[pts_h].type", "point_file");
  cf.insert_value("genetic", "region[pts_h].file", pt_fname);
  cf.insert_value("genetic", "region[pts_h].mode", "convex_hull");

  const auto keys = cf.get_keys_in_section("genetic");
  EXPECT_TRUE(keys.size() >= 15, "config_file::get_keys_in_section finds all [genetic] keys");

  const auto specs = genetic::parse_genetic_regions(cf, genetic::UnitMode::Default, boxlength);
  EXPECT_TRUE(specs.size() == 6, "Parsed all 6 named regions");

  const auto reg_wrap = genetic::FlaggedRegion::build(specs.at("wrap_sph"), levels, genetic::UnitMode::Default, 100.0);
  EXPECT_TRUE(reg_wrap.count(0) > 10, "Periodic-wrapped sphere flags cells across boundary");
  const auto c_wrap = reg_wrap.wrapped_centroid_mpch(0, levels[0]);
  // Centroid should be close to (0.01*32=0.32, 0.99*32=31.68, 0.5*32=16.0) within 1 cell spacing (2.0 Mpc/h)
  EXPECT_NEAR(levels[0].wrapped_delta_mpch(c_wrap[0], 0.32), 0.0, 1.5, "Wrapped sphere centroid x");
  EXPECT_NEAR(levels[0].wrapped_delta_mpch(c_wrap[1], 31.68), 0.0, 1.5, "Wrapped sphere centroid y");
  EXPECT_NEAR(levels[0].wrapped_delta_mpch(c_wrap[2], 16.0), 0.0, 1.5, "Wrapped sphere centroid z");

  const auto reg_ell = genetic::FlaggedRegion::build(specs.at("ell"), levels, genetic::UnitMode::Default, 100.0);
  EXPECT_TRUE(reg_ell.count(0) > 10, "Ellipsoid flags cells");

  const auto reg_box = genetic::FlaggedRegion::build(specs.at("box"), levels, genetic::UnitMode::Default, 100.0);
  // 8 Mpc/h = 4 cells -> dilated by 1 cell each side => 6^3 = 216 cells
  EXPECT_TRUE(reg_box.count(0) == 216, "Cube 4^3 dilated by 1 cell gives 6^3 = 216 cells");

  const auto reg_one = genetic::FlaggedRegion::build(specs.at("one"), levels, genetic::UnitMode::Default, 100.0);
  EXPECT_TRUE(reg_one.count(0) == 1, "Nearest flags exactly 1 cell");

  const auto reg_ptc = genetic::FlaggedRegion::build(specs.at("pts_c"), levels, genetic::UnitMode::Default, 100.0);
  EXPECT_TRUE(reg_ptc.count(0) >= 5 && reg_ptc.count(0) <= 7, "point_file cells mode flags unique occupied cells");

  const auto reg_pth = genetic::FlaggedRegion::build(specs.at("pts_h"), levels, genetic::UnitMode::Default, 100.0);
  EXPECT_TRUE(reg_pth.count(0) >= reg_ptc.count(0), "point_file convex_hull mode flags interior cells");

  // Unit conversion checks
  EXPECT_NEAR(genetic::convert_size_to_mpch(0.25, genetic::UnitMode::Box, 40.0), 10.0, 1e-12, "Box->Mpc/h size conversion");
  EXPECT_NEAR(genetic::convert_size_to_mpch(5.0, genetic::UnitMode::MpcH, 40.0), 5.0, 1e-12, "MpcH size identity");

  std::remove(pt_fname.c_str());
}

// ============================================================================
// Test 4: Simultaneous Linear Modifications & Analytic Delta chi^2
// ============================================================================
void test_linear_modifications_and_delta_chi2()
{
  std::cout << "[4/6] test_linear_modifications_and_delta_chi2..." << std::endl;
  const double boxlength = 32.0;

  // --- 4a. Unigrid 16^3: simultaneous overdensity(A), overdensity(B), potential(A), vx(A), Lz(A) ---
  {
    std::vector<genetic::LevelGeometry> levels{make_base_level(4, boxlength)};
    genetic::GeneticHierarchyContext ctx(levels, synthetic_tf, 1.5e-5, 220.0);

    genetic::RegionSpec rA, rB;
    rA.name = "A";
    rA.type = genetic::RegionType::Ellipsoid;
    rA.center_box = {0.5, 0.5, 0.5};
    rA.semi_axes_mpch = {6.5, 5.0, 4.5};

    rB.name = "B";
    rB.type = genetic::RegionType::Sphere;
    rB.center_box = {0.5, 0.5, 0.5};
    rB.radius_mpch = 10.0;

    std::map<std::string, genetic::FlaggedRegion> regs;
    regs["A"] = genetic::FlaggedRegion::build(rA, levels, genetic::UnitMode::Default, 220.0);
    regs["B"] = genetic::FlaggedRegion::build(rB, levels, genetic::UnitMode::Default, 220.0);

    genetic::MultiLevelField w(ctx);
    fill_gaussian(w.levels[0], 777);
    const double chi2_0 = w.levels[0].norm2();

    std::vector<genetic::ModificationSpec> mods = {
        {0, "A", genetic::QuantityType::Overdensity, genetic::TargetType::Relative, 1.6, -1.0},
        {1, "B", genetic::QuantityType::Overdensity, genetic::TargetType::Relative, 1.0, -1.0},
        {2, "A", genetic::QuantityType::Potential, genetic::TargetType::Relative, 1.2, -1.0},
        {3, "A", genetic::QuantityType::Vx, genetic::TargetType::Absolute, 0.0, -1.0},
        {4, "A", genetic::QuantityType::Lz, genetic::TargetType::Relative, 2.0, -1.0},
    };

    genetic::GeneticSolver solver(ctx, regs, 1.0, 10, 0.001);
    const auto sum = solver.solve(w, mods);

    for (const auto &r : sum.mod_results)
    {
      const double scale = std::max(1.0, std::fabs(r.target_resolved));
      EXPECT_NEAR(r.after_value, r.target_resolved, 1e-10 * scale,
                  "Unigrid linear target " + genetic::quantity_to_string(r.spec.quantity));
    }

    const double chi2_1 = w.levels[0].norm2();
    EXPECT_NEAR(sum.delta_chi2_linear, chi2_1 - chi2_0, 1e-8 * std::max(1.0, std::fabs(chi2_1 - chi2_0)),
                "Unigrid linear Delta chi^2 exact match");

    // Collinear/duplicate constraint must throw
    std::vector<genetic::ModificationSpec> bad_mods = {
        {0, "A", genetic::QuantityType::Overdensity, genetic::TargetType::Relative, 1.2, -1.0},
        {1, "A", genetic::QuantityType::Overdensity, genetic::TargetType::Relative, 1.5, -1.0},
    };
    EXPECT_THROWS(solver.solve(w, bad_mods), "Duplicate collinear linear constraints");
  }

  // --- 4b. Multi-level 2-level zoom: simultaneous overdensity + vx + Ly inside zoom patch ---
  {
    const double L = 64.0;
    std::vector<genetic::LevelGeometry> levels;
    levels.push_back(make_base_level(4, L));
    levels.push_back(make_zoom_level(5, L, 10, 10, 10, 12, 4));
    genetic::GeneticHierarchyContext ctx(levels, synthetic_tf, 1.5e-5, 220.0);

    genetic::RegionSpec rZ;
    rZ.name = "halo";
    rZ.type = genetic::RegionType::Sphere;
    rZ.center_box = {0.5, 0.5, 0.5};
    rZ.radius_mpch = 5.0;

    std::map<std::string, genetic::FlaggedRegion> regs;
    regs["halo"] = genetic::FlaggedRegion::build(rZ, levels, genetic::UnitMode::Default, 220.0);

    // Construct consistent zoom white noise from independent (u0, u1)
    genetic::MultiLevelField u_init(ctx);
    fill_gaussian(u_init.levels[0], 801);
    fill_gaussian(u_init.levels[1], 802);

    genetic::MultiLevelField w(ctx);
    w.zero();
    genetic::apply_independent_update_to_wnoise(ctx, u_init, w);

    std::vector<genetic::ModificationSpec> mods = {
        {0, "halo", genetic::QuantityType::Overdensity, genetic::TargetType::Relative, 1.5, -1.0},
        {1, "halo", genetic::QuantityType::Vx, genetic::TargetType::Absolute, 25.0, -1.0},
        {2, "halo", genetic::QuantityType::Ly, genetic::TargetType::Relative, 1.8, -1.0},
    };

    genetic::GeneticSolver solver(ctx, regs, 1.0, 10, 0.001);
    const auto sum = solver.solve(w, mods);

    for (const auto &r : sum.mod_results)
    {
      const double scale = std::max(1.0, std::fabs(r.target_resolved));
      EXPECT_NEAR(r.after_value, r.target_resolved, 1e-10 * scale,
                  "Zoom linear target " + genetic::quantity_to_string(r.spec.quantity));
    }
    EXPECT_TRUE(std::isfinite(sum.delta_chi2_linear), "Zoom linear Delta chi^2 is finite");
  }
}

// ============================================================================
// Test 5: Quadratic Filtered Variance Operator Symmetry & Iterative Solver
// ============================================================================
void test_quadratic_variance_operator_and_solver()
{
  std::cout << "[5/6] test_quadratic_variance_operator_and_solver..." << std::endl;
  const double boxlength = 32.0;

  // --- 5a. Operator Hermitian symmetry & PSD ---
  {
    auto g = make_base_level(4, boxlength);
    std::vector<genetic::LevelGeometry> levels{g};
    genetic::RegionSpec rs;
    rs.name = "sph";
    rs.type = genetic::RegionType::Sphere;
    rs.center_box = {0.5, 0.5, 0.5};
    rs.radius_mpch = 9.0;
    auto reg = genetic::FlaggedRegion::build(rs, levels, genetic::UnitMode::Default, 100.0);

    genetic::LevelField x(g), y(g), qx(g), qy(g);
    fill_gaussian(x, 901);
    fill_gaussian(y, 902);

    const double xQx = genetic::apply_filtered_variance_operator(x, reg.flagged_cells[0], 5.0, 1.0, qx);
    genetic::apply_filtered_variance_operator(y, reg.flagged_cells[0], 5.0, 1.0, qy);

    const double xQy = x.inner_product(qy);
    const double yQx = y.inner_product(qx);
    const double xQx_dot = x.inner_product(qx);

    EXPECT_TRUE(xQx >= 0.0, "Filtered variance operator is positive semi-definite");
    EXPECT_NEAR(xQx, xQx_dot, 1e-11 * std::max(1.0, xQx), "Returned variance equals <x, Qx>");
    EXPECT_NEAR(xQy, yQx, 1e-11 * std::max(1.0, std::fabs(xQy)), "Filtered variance operator is Hermitian");
  }

  // --- 5b. Unigrid simultaneous overdensity (fixed) + variance (1.8x) & exact Delta chi^2 ---
  {
    std::vector<genetic::LevelGeometry> levels{make_base_level(4, boxlength)};
    genetic::GeneticHierarchyContext ctx(levels, synthetic_tf, 1.5e-5, 220.0);

    genetic::RegionSpec rs;
    rs.name = "halo";
    rs.type = genetic::RegionType::Sphere;
    rs.center_box = {0.5, 0.5, 0.5};
    rs.radius_mpch = 9.0;

    std::map<std::string, genetic::FlaggedRegion> regs;
    regs["halo"] = genetic::FlaggedRegion::build(rs, levels, genetic::UnitMode::Default, 220.0);

    genetic::MultiLevelField w(ctx);
    fill_gaussian(w.levels[0], 950);
    const double chi2_0 = w.levels[0].norm2();

    std::vector<genetic::ModificationSpec> mods = {
        {0, "halo", genetic::QuantityType::Overdensity, genetic::TargetType::Relative, 1.0, -1.0},
        {1, "halo", genetic::QuantityType::Variance, genetic::TargetType::Relative, 1.8, 5.0},
    };

    genetic::GeneticSolver solver(ctx, regs, 1.0, 10, 0.001);
    const auto sum = solver.solve(w, mods);

    EXPECT_NEAR(sum.mod_results[0].after_value, sum.mod_results[0].target_resolved,
                1e-10 * std::max(1.0, std::fabs(sum.mod_results[0].target_resolved)),
                "Linear overdensity preserved during quadratic variance modification");
    EXPECT_NEAR(sum.mod_results[1].after_value, sum.mod_results[1].target_resolved,
                0.002 * std::fabs(sum.mod_results[1].target_resolved),
                "Quadratic variance reaches 1.8x target within precision");

    const double chi2_1 = w.levels[0].norm2();
    EXPECT_NEAR(sum.delta_chi2_total, chi2_1 - chi2_0, 1e-6 * std::max(1.0, std::fabs(chi2_1 - chi2_0)),
                "Unigrid total Delta chi^2 matches exact ||w_after||^2 - ||w_before||^2");
  }

  // --- 5c. Multi-level zoom simultaneous overdensity (1.2x) + variance (0.7x) ---
  {
    const double L = 64.0;
    std::vector<genetic::LevelGeometry> levels;
    levels.push_back(make_base_level(4, L));
    levels.push_back(make_zoom_level(5, L, 10, 10, 10, 12, 4));
    genetic::GeneticHierarchyContext ctx(levels, synthetic_tf, 1.5e-5, 220.0);

    genetic::RegionSpec rs;
    rs.name = "halo";
    rs.type = genetic::RegionType::Sphere;
    rs.center_box = {0.5, 0.5, 0.5};
    rs.radius_mpch = 7.0;

    std::map<std::string, genetic::FlaggedRegion> regs;
    regs["halo"] = genetic::FlaggedRegion::build(rs, levels, genetic::UnitMode::Default, 220.0);

    genetic::MultiLevelField u_init(ctx), w(ctx);
    fill_gaussian(u_init.levels[0], 960);
    fill_gaussian(u_init.levels[1], 961);
    w.zero();
    genetic::apply_independent_update_to_wnoise(ctx, u_init, w);

    std::vector<genetic::ModificationSpec> mods = {
        {0, "halo", genetic::QuantityType::Overdensity, genetic::TargetType::Relative, 1.2, -1.0},
        {1, "halo", genetic::QuantityType::Variance, genetic::TargetType::Relative, 0.7, 4.0},
    };

    genetic::GeneticSolver solver(ctx, regs, 1.0, 10, 0.001);
    const auto sum = solver.solve(w, mods);

    EXPECT_NEAR(sum.mod_results[0].after_value, sum.mod_results[0].target_resolved,
                1e-10 * std::max(1.0, std::fabs(sum.mod_results[0].target_resolved)),
                "Zoom linear overdensity preserved during quadratic variance modification");
    EXPECT_NEAR(sum.mod_results[1].after_value, sum.mod_results[1].target_resolved,
                0.002 * std::fabs(sum.mod_results[1].target_resolved),
                "Zoom quadratic variance reaches 0.7x target within precision");
  }
}

// ============================================================================
// Test 6: Config Validation & Error Handling
// ============================================================================
void test_validation_and_error_paths()
{
  std::cout << "[6/6] test_validation_and_error_paths..." << std::endl;

  EXPECT_THROWS(genetic::parse_quantity_type("bogus_qty"), "Unknown quantity");
  EXPECT_THROWS(genetic::parse_target_type("multiplicative"), "Unknown target type");
  EXPECT_THROWS(genetic::parse_unit_mode("parsecs"), "Unknown unit mode");

  const double L = 32.0;
  std::vector<genetic::LevelGeometry> levels{make_base_level(4, L)};
  genetic::GeneticHierarchyContext ctx(levels, synthetic_tf, 1.5e-5, 220.0);

  // Empty region on finest level must throw
  genetic::RegionSpec empty_reg;
  empty_reg.name = "tiny";
  empty_reg.type = genetic::RegionType::Sphere;
  empty_reg.center_box = {0.0, 0.0, 0.0};
  empty_reg.radius_mpch = 0.01; // far smaller than cell center distance sqrt(3)*dx/2
  EXPECT_THROWS(genetic::FlaggedRegion::build(empty_reg, levels, genetic::UnitMode::Default, 100.0),
                "Empty region on finest level");

  // Missing filtering_scale & filtering_scale < dx & negative variance target
  genetic::RegionSpec valid_reg;
  valid_reg.name = "r";
  valid_reg.type = genetic::RegionType::Sphere;
  valid_reg.center_box = {0.5, 0.5, 0.5};
  valid_reg.radius_mpch = 8.0;
  std::map<std::string, genetic::FlaggedRegion> regs;
  regs["r"] = genetic::FlaggedRegion::build(valid_reg, levels, genetic::UnitMode::Default, 100.0);

  genetic::MultiLevelField w(ctx);
  fill_gaussian(w.levels[0], 1234);
  genetic::GeneticSolver solver(ctx, regs, 1.0, 10, 0.001);

  EXPECT_THROWS(solver.solve(w, {{0, "no_such_region", genetic::QuantityType::Overdensity, genetic::TargetType::Relative, 1.2, -1.0}}),
                "Unknown region name");
  EXPECT_THROWS(solver.solve(w, {{0, "r", genetic::QuantityType::Variance, genetic::TargetType::Relative, 1.2, -1.0}}),
                "Missing filtering_scale for variance");
  EXPECT_THROWS(solver.solve(w, {{0, "r", genetic::QuantityType::Variance, genetic::TargetType::Relative, 1.2, 0.5}}),
                "filtering_scale smaller than finest dx=2.0 Mpc/h");
  EXPECT_THROWS(solver.solve(w, {{0, "r", genetic::QuantityType::Variance, genetic::TargetType::Absolute, -0.01, 5.0}}),
                "Negative absolute variance target");
}

} // namespace

int main()
{
  music::logger::set_level(music::log_level::warning);

  test_unitary_fft_and_parseval();
  test_multilevel_adjoint_exactness();
  test_regions_geometry_wrapping_and_shifts();
  test_linear_modifications_and_delta_chi2();
  test_quadratic_variance_operator_and_solver();
  test_validation_and_error_paths();

  if (g_failures == 0)
  {
    std::cout << "ALL 6 GENETIC UNIT TEST GROUPS PASSED." << std::endl;
    return 0;
  }
  std::cerr << g_failures << " CHECK(S) FAILED." << std::endl;
  return 1;
}
