// This file is part of MUSIC2
// A software package to generate ICs for cosmological simulations
//
// Genetic modifications region specification and cell flagging.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "config_file.hh"
#include "general.hh"
#include "mesh.hh"

namespace genetic
{

//! Unit system for [genetic] spatial parameters
enum class UnitMode
{
  Default, //!< Centers & point_file coords in box [0,1); sizes & filtering_scale in Mpc/h
  Box,     //!< All spatial quantities in fractional box units [0,1)
  MpcH     //!< All spatial quantities in comoving Mpc/h
};

//! Geometry type for a named [genetic] region
enum class RegionType
{
  Sphere,
  Ellipsoid,
  Cube,
  Nearest,
  PointFile
};

//! Interpretation mode for point_file regions
enum class PointFileMode
{
  Cells,      //!< Flag exact grid cells containing listed Lagrangian points
  ConvexHull  //!< Flag grid cells inside the 3D convex hull of listed points
};

//! Grid geometry and coordinate mapping for one level in the TF white-noise hierarchy
struct LevelGeometry
{
  unsigned level = 0;
  bool is_periodic = true;

  //! Full FFT grid dimensions (including padding on refinement levels)
  size_t nx = 0, ny = 0, nz = 0;
  //! FFTW r2c real-space stride along z: 2 * (nz / 2 + 1)
  size_t nzp = 0;
  //! Padding cells per side (0 on base periodic level)
  size_t pad_x = 0, pad_y = 0, pad_z = 0;

  //! Unpadded rh_TF absolute offset (in cells of this level, in MUSIC's shifted domain)
  int ox_abs = 0, oy_abs = 0, oz_abs = 0;
  //! Relative offset of unpadded patch in parent level cells (rh_TF.offset)
  int ox_rel = 0, oy_rel = 0, oz_rel = 0;

  //! Optional output interior bounds in grid indices [out_beg, out_end) matching rh_Poisson.
  //! When out_end_* == 0 (default), falls back to [0, n) on periodic grids or [pad, n - pad) on zoom grids.
  size_t out_beg_x = 0, out_end_x = 0;
  size_t out_beg_y = 0, out_end_y = 0;
  size_t out_beg_z = 0, out_end_z = 0;

  //! Full periodic box length in Mpc/h
  double boxlength = 1.0;
  //! Cell spacing in Mpc/h: boxlength / 2^level
  double dx = 1.0;
  //! Physical size of this FFT grid (including padding) in Mpc/h
  std::array<double, 3> lx{{1.0, 1.0, 1.0}};
  //! Domain coordinate shift rshift = -xshift / 2^levelmin in box units [0,1)
  std::array<double, 3> rshift{{0.0, 0.0, 0.0}};

  size_t num_cells() const noexcept { return nx * ny * nz; }
  size_t nz_complex() const noexcept { return nz / 2 + 1; }
  size_t num_complex() const noexcept { return nx * ny * (nz / 2 + 1); }

  //! Compact 3D index without FFTW z-padding
  inline size_t linear_index(size_t i, size_t j, size_t k) const noexcept
  {
    return (i * ny + j) * nz + k;
  }

  //! Unpack compact 3D index into (i, j, k)
  inline void coords_from_linear_index(size_t idx, size_t &i, size_t &j, size_t &k) const noexcept
  {
    k = idx % nz;
    const size_t tmp = idx / nz;
    j = tmp % ny;
    i = tmp / ny;
  }

  //! Output-valid interior index range [interior_beg, interior_end) along each axis
  inline size_t interior_beg_x() const noexcept { return (out_end_x > 0) ? out_beg_x : (is_periodic ? 0 : pad_x); }
  inline size_t interior_end_x() const noexcept { return (out_end_x > 0) ? out_end_x : (is_periodic ? nx : (nx - pad_x)); }
  inline size_t interior_beg_y() const noexcept { return (out_end_y > 0) ? out_beg_y : (is_periodic ? 0 : pad_y); }
  inline size_t interior_end_y() const noexcept { return (out_end_y > 0) ? out_end_y : (is_periodic ? ny : (ny - pad_y)); }
  inline size_t interior_beg_z() const noexcept { return (out_end_z > 0) ? out_beg_z : (is_periodic ? 0 : pad_z); }
  inline size_t interior_end_z() const noexcept { return (out_end_z > 0) ? out_end_z : (is_periodic ? nz : (nz - pad_z)); }

  //! True if (i, j, k) lies inside the output-valid unpadded interior of this level
  inline bool is_interior(size_t i, size_t j, size_t k) const noexcept
  {
    if (is_periodic)
      return true;
    return (i >= interior_beg_x() && i < interior_end_x() &&
            j >= interior_beg_y() && j < interior_end_y() &&
            k >= interior_beg_z() && k < interior_end_z());
  }

  //! Wrap a fractional box coordinate into [0, 1)
  static inline double wrap_unit(double x) noexcept
  {
    x = std::fmod(x, 1.0);
    if (x < 0.0)
      x += 1.0;
    if (x >= 1.0)
      x -= 1.0;
    return x;
  }

  //! Wrap signed displacement (a - b) in Mpc/h into [-boxlength/2, boxlength/2)
  inline double wrapped_delta_mpch(double a, double b) const noexcept
  {
    double d = a - b;
    const double half = 0.5 * boxlength;
    while (d >= half)
      d -= boxlength;
    while (d < -half)
      d += boxlength;
    return d;
  }

  //! Shifted fractional box coordinate of cell center (in MUSIC's internal shifted coordinates)
  inline std::array<double, 3> cell_center_box_shifted(size_t i, size_t j, size_t k) const noexcept
  {
    const double inv_n = 1.0 / static_cast<double>(1ull << level);
    return {
        (static_cast<double>(ox_abs - static_cast<int>(pad_x) + static_cast<int>(i)) + 0.5) * inv_n,
        (static_cast<double>(oy_abs - static_cast<int>(pad_y) + static_cast<int>(j)) + 0.5) * inv_n,
        (static_cast<double>(oz_abs - static_cast<int>(pad_z) + static_cast<int>(k)) + 0.5) * inv_n};
  }

  //! Unshifted fractional box coordinate of cell center in [0, 1) (matching user ref_center & point_file)
  inline std::array<double, 3> cell_center_box_unshifted(size_t i, size_t j, size_t k) const noexcept
  {
    const auto s = cell_center_box_shifted(i, j, k);
    return {wrap_unit(s[0] + rshift[0]), wrap_unit(s[1] + rshift[1]), wrap_unit(s[2] + rshift[2])};
  }

  //! Unshifted comoving coordinate of cell center in [0, boxlength) Mpc/h
  inline std::array<double, 3> cell_center_mpch_unshifted(size_t i, size_t j, size_t k) const noexcept
  {
    const auto u = cell_center_box_unshifted(i, j, k);
    return {u[0] * boxlength, u[1] * boxlength, u[2] * boxlength};
  }

  //! Map an unshifted fractional box coordinate in [0, 1) to grid cell index (i, j, k); returns false if outside interior
  bool point_box_unshifted_to_cell(const std::array<double, 3> &x_box, size_t &i, size_t &j, size_t &k) const noexcept;
};

//! Build LevelGeometry list for levels levelmin_TF .. levelmax from MUSIC's refinement_hierarchy.
//! If rh_Poisson is provided, refinement levels record the output-valid interior bounds of rh_Poisson
//! inside the expanded/cubified rh_TF patch.
std::vector<LevelGeometry> build_level_geometries(const refinement_hierarchy &rh_TF,
                                                  unsigned levelmin_TF,
                                                  double boxlength,
                                                  const refinement_hierarchy *rh_Poisson = nullptr);

//! Parse [genetic] units = default | box | Mpc_h
UnitMode parse_unit_mode(const std::string &str);

//! Convert a center coordinate triple from configured units to unshifted box units [0, 1)
std::array<double, 3> parse_center_to_box(const std::string &str, UnitMode units, double boxlength);

//! Convert a physical size (radius, semi-axis, side, filtering_scale) to Mpc/h
double convert_size_to_mpch(double val, UnitMode units, double boxlength);

//! Parsed configuration of one named region in [genetic]
struct RegionSpec
{
  std::string name;
  RegionType type = RegionType::Sphere;
  std::array<double, 3> center_box{{0.5, 0.5, 0.5}}; //!< Unshifted center in [0, 1)
  double radius_mpch = 0.0;
  std::array<double, 3> semi_axes_mpch{{0.0, 0.0, 0.0}};
  std::array<double, 3> extent_mpch{{0.0, 0.0, 0.0}};
  std::string point_file;
  PointFileMode point_mode = PointFileMode::Cells;
  bool has_point_shift = false;
  std::array<int, 3> point_shift{{0, 0, 0}};
  unsigned point_levelmin = 0;
  size_t expand_cells = 0;
};

//! Flagged Lagrangian cell set across all TF levels for one named region
class FlaggedRegion
{
public:
  std::string name;
  //! Sorted unique compact cell indices (linear_index) per TF level m = 0 .. L-1
  std::vector<std::vector<size_t>> flagged_cells;

  //! Construct flagged cell masks on all levels from a RegionSpec
  static FlaggedRegion build(const RegionSpec &spec,
                             const std::vector<LevelGeometry> &levels,
                             UnitMode units,
                             double vfact);

  //! Number of flagged cells on TF level m
  size_t count(size_t m) const noexcept { return flagged_cells[m].size(); }

  //! Wrapped centroid of flagged cells on TF level m in comoving Mpc/h (unshifted coordinates)
  std::array<double, 3> wrapped_centroid_mpch(size_t m, const LevelGeometry &geom) const;

  //! Approximate linear physical extent (Mpc/h) of flagged cells on TF level m
  double approximate_extent_mpch(size_t m, const LevelGeometry &geom) const;
};

//! Parse all region[<name>].* blocks defined in [genetic]
std::map<std::string, RegionSpec> parse_genetic_regions(const config_file &cf,
                                                        UnitMode units,
                                                        double boxlength);

} // namespace genetic
