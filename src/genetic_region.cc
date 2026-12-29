// This file is part of MUSIC2
// A software package to generate ICs for cosmological simulations
//
// Genetic modifications region specification and cell flagging.

#include "genetic_region.hh"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>

#include "logger.hh"

namespace genetic
{

namespace
{

std::string to_lower(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

std::array<double, 3> parse_triple_double(const std::string &str, const std::string &key_desc)
{
  std::array<double, 3> v{{0.0, 0.0, 0.0}};
  std::string cleaned = str;
  for (char &c : cleaned)
    if (c == ',')
      c = ' ';
  std::istringstream iss(cleaned);
  if (!(iss >> v[0] >> v[1] >> v[2]))
    throw std::runtime_error("Failed to parse 3-vector for " + key_desc + " from '" + str + "'");
  std::string extra;
  if (iss >> extra)
    throw std::runtime_error("Unexpected trailing tokens in 3-vector for " + key_desc + " from '" + str + "'");
  return v;
}

std::array<int, 3> parse_triple_int(const std::string &str, const std::string &key_desc)
{
  std::array<int, 3> v{{0, 0, 0}};
  std::string cleaned = str;
  for (char &c : cleaned)
    if (c == ',')
      c = ' ';
  std::istringstream iss(cleaned);
  if (!(iss >> v[0] >> v[1] >> v[2]))
    throw std::runtime_error("Failed to parse integer 3-vector for " + key_desc + " from '" + str + "'");
  return v;
}

//! Signed periodic displacement (val - anc) wrapped into [-0.5, 0.5) in fractional box units
inline double wrapped_delta_unit(double val, double anc) noexcept
{
  double d = val - anc;
  d -= std::floor(d + 0.5);
  return d;
}

//! Scale-normalized 3D incremental convex hull (Beneath-Beyond) immune to coplanar/FMA
//! degeneracies and floating-point underflow at arbitrary zoom depths (levelmax >= 16).
struct SimpleConvexHull3D
{
  struct Vec3
  {
    double x, y, z;
  };
  struct Face
  {
    size_t a, b, c;
    Vec3 v0;
    Vec3 n; //!< Unit outward normal in scale-normalized coordinates
  };

  Vec3 anchor{0.0, 0.0, 0.0};
  double inv_scale = 1.0;
  std::vector<Face> faces;

  static inline Vec3 sub(const Vec3 &u, const Vec3 &v) noexcept { return {u.x - v.x, u.y - v.y, u.z - v.z}; }
  static inline double dot(const Vec3 &u, const Vec3 &v) noexcept { return u.x * v.x + u.y * v.y + u.z * v.z; }
  static inline Vec3 cross(const Vec3 &u, const Vec3 &v) noexcept
  {
    return {u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
  }
  static inline double norm2(const Vec3 &u) noexcept { return dot(u, u); }

  static bool make_outward_face(const std::vector<Vec3> &pts, size_t a, size_t b, size_t c,
                                const Vec3 &interior, Face &out) noexcept
  {
    Vec3 n = cross(sub(pts[b], pts[a]), sub(pts[c], pts[a]));
    const double nlen = std::sqrt(norm2(n));
    if (nlen <= 1e-18)
      return false;
    n = {n.x / nlen, n.y / nlen, n.z / nlen};
    if (dot(n, sub(interior, pts[a])) > 0.0)
    {
      std::swap(b, c);
      n = {-n.x, -n.y, -n.z};
    }
    out = {a, b, c, pts[a], n};
    return true;
  }

  //! Build convex hull from periodic fractional box coordinates [0, 1)
  void build_from_box_points(const std::vector<double> &points_box)
  {
    const size_t npts = points_box.size() / 3;
    if (npts < 4)
      throw std::runtime_error("convex_hull point cloud requires at least 4 points");

    // Step 1: Compute periodic-safe circular-mean anchor, then refine to unwrapped arithmetic centroid
    std::array<double, 3> sum_sin{{0.0, 0.0, 0.0}};
    std::array<double, 3> sum_cos{{0.0, 0.0, 0.0}};
    for (size_t p = 0; p < npts; ++p)
    {
      for (int d = 0; d < 3; ++d)
      {
        const double theta = 2.0 * M_PI * points_box[3 * p + d];
        sum_sin[d] += std::sin(theta);
        sum_cos[d] += std::cos(theta);
      }
    }
    std::array<double, 3> anc{{0.0, 0.0, 0.0}};
    for (int d = 0; d < 3; ++d)
    {
      double angle = std::atan2(sum_sin[d], sum_cos[d]);
      if (angle < 0.0)
        angle += 2.0 * M_PI;
      anc[d] = angle / (2.0 * M_PI);
    }
    std::array<double, 3> sum_rel{{0.0, 0.0, 0.0}};
    for (size_t p = 0; p < npts; ++p)
      for (int d = 0; d < 3; ++d)
        sum_rel[d] += wrapped_delta_unit(points_box[3 * p + d], anc[d]);
    for (int d = 0; d < 3; ++d)
      anc[d] = LevelGeometry::wrap_unit(anc[d] + sum_rel[d] / static_cast<double>(npts));
    anchor = {anc[0], anc[1], anc[2]};

    // Step 2: Unwrap relative to centered anchor and determine cloud diameter for O(1) scale normalization
    std::vector<Vec3> raw(npts);
    for (size_t p = 0; p < npts; ++p)
    {
      raw[p] = {wrapped_delta_unit(points_box[3 * p + 0], anchor.x),
                wrapped_delta_unit(points_box[3 * p + 1], anchor.y),
                wrapped_delta_unit(points_box[3 * p + 2], anchor.z)};
    }

    size_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    double best = -1.0;
    for (size_t i = 0; i < npts; ++i)
    {
      const double d2 = norm2(sub(raw[i], raw[0]));
      if (d2 > best)
      {
        best = d2;
        i0 = i;
      }
    }
    best = -1.0;
    for (size_t i = 0; i < npts; ++i)
    {
      const double d2 = norm2(sub(raw[i], raw[i0]));
      if (d2 > best)
      {
        best = d2;
        i1 = i;
      }
    }
    if (!(best > 0.0))
      throw std::runtime_error("convex_hull point cloud is degenerate (all points coincide)");

    const double scale = std::sqrt(best);
    inv_scale = 1.0 / scale;

    // Rescale all points to dimensionless O(1) coordinates (diameter ~ 1)
    std::vector<Vec3> pts(npts);
    for (size_t i = 0; i < npts; ++i)
      pts[i] = {raw[i].x * inv_scale, raw[i].y * inv_scale, raw[i].z * inv_scale};

    const Vec3 e01 = sub(pts[i1], pts[i0]); // unit length
    best = -1.0;
    for (size_t i = 0; i < npts; ++i)
    {
      const double area2 = norm2(cross(e01, sub(pts[i], pts[i0])));
      if (area2 > best)
      {
        best = area2;
        i2 = i;
      }
    }
    if (best <= 1e-20)
      throw std::runtime_error("convex_hull point cloud is collinear");

    Vec3 n012 = cross(e01, sub(pts[i2], pts[i0]));
    const double n012_len = std::sqrt(norm2(n012));
    n012 = {n012.x / n012_len, n012.y / n012_len, n012.z / n012_len};
    best = -1.0;
    for (size_t i = 0; i < npts; ++i)
    {
      const double dist = std::fabs(dot(n012, sub(pts[i], pts[i0])));
      if (dist > best)
      {
        best = dist;
        i3 = i;
      }
    }
    if (best <= 1e-12)
      throw std::runtime_error("convex_hull point cloud is coplanar");

    const Vec3 interior{
        0.25 * (pts[i0].x + pts[i1].x + pts[i2].x + pts[i3].x),
        0.25 * (pts[i0].y + pts[i1].y + pts[i2].y + pts[i3].y),
        0.25 * (pts[i0].z + pts[i1].z + pts[i2].z + pts[i3].z)};

    faces.clear();
    const size_t tet[4][3] = {{i0, i1, i2}, {i0, i1, i3}, {i0, i2, i3}, {i1, i2, i3}};
    for (int f = 0; f < 4; ++f)
    {
      Face face;
      if (make_outward_face(pts, tet[f][0], tet[f][1], tet[f][2], interior, face))
        faces.push_back(face);
    }

    constexpr double eps = 1e-12;
    for (size_t p = 0; p < npts; ++p)
    {
      if (p == i0 || p == i1 || p == i2 || p == i3)
        continue;

      std::vector<size_t> visible;
      for (size_t f = 0; f < faces.size(); ++f)
      {
        if (dot(faces[f].n, sub(pts[p], faces[f].v0)) > eps)
          visible.push_back(f);
      }
      if (visible.empty())
        continue;

      // Collect directed edges of visible faces; horizon edges are those whose reverse is not visible
      std::set<std::pair<size_t, size_t>> vis_edges;
      std::vector<std::pair<size_t, size_t>> all_edges;
      all_edges.reserve(visible.size() * 3);
      for (size_t fi : visible)
      {
        const Face &fc = faces[fi];
        all_edges.emplace_back(fc.a, fc.b);
        all_edges.emplace_back(fc.b, fc.c);
        all_edges.emplace_back(fc.c, fc.a);
        vis_edges.emplace(fc.a, fc.b);
        vis_edges.emplace(fc.b, fc.c);
        vis_edges.emplace(fc.c, fc.a);
      }

      // Remove visible faces
      std::vector<unsigned char> is_vis(faces.size(), 0);
      for (size_t fi : visible)
        is_vis[fi] = 1;
      std::vector<Face> kept;
      kept.reserve(faces.size());
      for (size_t f = 0; f < faces.size(); ++f)
        if (!is_vis[f])
          kept.push_back(faces[f]);
      faces.swap(kept);

      // Add new faces along horizon edges
      for (const auto &e : all_edges)
      {
        if (vis_edges.find({e.second, e.first}) == vis_edges.end())
        {
          Face nf;
          if (make_outward_face(pts, e.first, e.second, p, interior, nf))
            faces.push_back(nf);
        }
      }
    }
  }

  bool contains_box(const std::array<double, 3> &x_box) const noexcept
  {
    const Vec3 q{wrapped_delta_unit(x_box[0], anchor.x) * inv_scale,
                 wrapped_delta_unit(x_box[1], anchor.y) * inv_scale,
                 wrapped_delta_unit(x_box[2], anchor.z) * inv_scale};
    for (const auto &f : faces)
    {
      if (dot(f.n, sub(q, f.v0)) > 1e-11)
        return false;
    }
    return true;
  }
};

void dilate_flagged_cells(std::vector<size_t> &cells, const LevelGeometry &geom, size_t n_expand)
{
  if (n_expand == 0 || cells.empty())
    return;

  std::vector<unsigned char> mask(geom.num_cells(), 0);
  for (size_t idx : cells)
    mask[idx] = 1;

  for (size_t step = 0; step < n_expand; ++step)
  {
    std::vector<unsigned char> next_mask = mask;
    for (size_t idx : cells)
    {
      size_t ix = 0, iy = 0, iz = 0;
      geom.coords_from_linear_index(idx, ix, iy, iz);
      for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dz = -1; dz <= 1; ++dz)
          {
            if (dx == 0 && dy == 0 && dz == 0)
              continue;
            long nx_i = static_cast<long>(ix) + dx;
            long ny_i = static_cast<long>(iy) + dy;
            long nz_i = static_cast<long>(iz) + dz;
            if (geom.is_periodic)
            {
              nx_i = (nx_i + static_cast<long>(geom.nx)) % static_cast<long>(geom.nx);
              ny_i = (ny_i + static_cast<long>(geom.ny)) % static_cast<long>(geom.ny);
              nz_i = (nz_i + static_cast<long>(geom.nz)) % static_cast<long>(geom.nz);
            }
            else
            {
              if (nx_i < static_cast<long>(geom.interior_beg_x()) || nx_i >= static_cast<long>(geom.interior_end_x()) ||
                  ny_i < static_cast<long>(geom.interior_beg_y()) || ny_i >= static_cast<long>(geom.interior_end_y()) ||
                  nz_i < static_cast<long>(geom.interior_beg_z()) || nz_i >= static_cast<long>(geom.interior_end_z()))
                continue;
            }
            next_mask[geom.linear_index(static_cast<size_t>(nx_i),
                                        static_cast<size_t>(ny_i),
                                        static_cast<size_t>(nz_i))] = 1;
          }
    }
    mask.swap(next_mask);
    cells.clear();
    for (size_t idx = 0; idx < mask.size(); ++idx)
      if (mask[idx])
        cells.push_back(idx);
  }
}

void check_boundary_safety(const std::string &region_name,
                           const std::vector<size_t> &cells,
                           const LevelGeometry &geom)
{
  if (geom.is_periodic || cells.empty())
    return;

  constexpr size_t border_safety = 3;
  const size_t ibeg = geom.interior_beg_x();
  const size_t iend = geom.interior_end_x();
  const size_t jbeg = geom.interior_beg_y();
  const size_t jend = geom.interior_end_y();
  const size_t kbeg = geom.interior_beg_z();
  const size_t kend = geom.interior_end_z();
  bool near_edge = false;
  for (size_t idx : cells)
  {
    size_t ix = 0, iy = 0, iz = 0;
    geom.coords_from_linear_index(idx, ix, iy, iz);
    if (ix < ibeg + border_safety || ix + border_safety >= iend ||
        iy < jbeg + border_safety || iy + border_safety >= jend ||
        iz < kbeg + border_safety || iz + border_safety >= kend)
    {
      near_edge = true;
      break;
    }
  }
  if (near_edge)
  {
    music::wlog << "WARNING [genetic]: region '" << region_name << "' on level " << geom.level
                << " has flagged cells within " << border_safety
                << " cells of the zoom patch boundary. This may degrade multi-level accuracy." << std::endl;
  }
}

} // namespace

bool LevelGeometry::point_box_unshifted_to_cell(const std::array<double, 3> &x_box,
                                                size_t &i, size_t &j, size_t &k) const noexcept
{
  const double n_full = static_cast<double>(1ull << level);
  std::array<int, 3> cell_idx{{0, 0, 0}};
  const std::array<int, 3> o_abs{{ox_abs, oy_abs, oz_abs}};
  const std::array<size_t, 3> pad{{pad_x, pad_y, pad_z}};
  const std::array<size_t, 3> n_arr{{nx, ny, nz}};

  const std::array<size_t, 3> ibeg{{interior_beg_x(), interior_beg_y(), interior_beg_z()}};
  const std::array<size_t, 3> iend{{interior_end_x(), interior_end_y(), interior_end_z()}};

  for (int d = 0; d < 3; ++d)
  {
    const double x_shifted = wrap_unit(x_box[d] - rshift[d]);
    const int global_cell = static_cast<int>(std::floor(x_shifted * n_full)) % static_cast<int>(1ull << level);
    if (is_periodic)
    {
      int idx = global_cell - o_abs[d];
      const int n_int = static_cast<int>(n_arr[d]);
      idx = ((idx % n_int) + n_int) % n_int;
      cell_idx[d] = idx;
    }
    else
    {
      const int n_full_int = static_cast<int>(1ull << level);
      const int start_unpadded = o_abs[d];
      int rel = global_cell - start_unpadded;
      // Handle periodic wrap of the patch relative to [0, n_full)
      while (rel < -n_full_int / 2)
        rel += n_full_int;
      while (rel >= n_full_int / 2)
        rel -= n_full_int;

      const int grid_i = rel + static_cast<int>(pad[d]);
      if (grid_i < static_cast<int>(ibeg[d]) || grid_i >= static_cast<int>(iend[d]))
        return false;
      cell_idx[d] = grid_i;
    }
  }

  i = static_cast<size_t>(cell_idx[0]);
  j = static_cast<size_t>(cell_idx[1]);
  k = static_cast<size_t>(cell_idx[2]);
  return true;
}

std::vector<LevelGeometry> build_level_geometries(const refinement_hierarchy &rh_TF,
                                                  unsigned levelmin_TF,
                                                  double boxlength,
                                                  const refinement_hierarchy *rh_Poisson)
{
  const unsigned levelmax = rh_TF.levelmax();
  const auto rshift = rh_TF.get_coord_shift();

  std::vector<LevelGeometry> levels;
  levels.reserve(levelmax - levelmin_TF + 1);

  for (unsigned ilevel = levelmin_TF; ilevel <= levelmax; ++ilevel)
  {
    LevelGeometry g;
    g.level = ilevel;
    g.is_periodic = (ilevel == levelmin_TF);
    g.boxlength = boxlength;
    g.dx = boxlength / static_cast<double>(1ull << ilevel);
    g.rshift = {rshift[0], rshift[1], rshift[2]};

    if (g.is_periodic)
    {
      const size_t nbase = static_cast<size_t>(1ull << ilevel);
      g.nx = nbase;
      g.ny = nbase;
      g.nz = nbase;
      g.pad_x = g.pad_y = g.pad_z = 0;
      g.ox_abs = g.oy_abs = g.oz_abs = 0;
      g.ox_rel = g.oy_rel = g.oz_rel = 0;
      g.out_beg_x = g.out_beg_y = g.out_beg_z = 0;
      g.out_end_x = g.out_end_y = g.out_end_z = nbase;
    }
    else
    {
      const size_t sx = rh_TF.size(ilevel, 0);
      const size_t sy = rh_TF.size(ilevel, 1);
      const size_t sz = rh_TF.size(ilevel, 2);
      if (rh_TF.get_margin() > 0)
      {
        g.pad_x = static_cast<size_t>(rh_TF.get_margin());
        g.pad_y = static_cast<size_t>(rh_TF.get_margin());
        g.pad_z = static_cast<size_t>(rh_TF.get_margin());
      }
      else
      {
        g.pad_x = sx / 2;
        g.pad_y = sy / 2;
        g.pad_z = sz / 2;
      }
      g.nx = sx + 2 * g.pad_x;
      g.ny = sy + 2 * g.pad_y;
      g.nz = sz + 2 * g.pad_z;
      g.ox_abs = rh_TF.offset_abs(ilevel, 0);
      g.oy_abs = rh_TF.offset_abs(ilevel, 1);
      g.oz_abs = rh_TF.offset_abs(ilevel, 2);
      g.ox_rel = rh_TF.offset(ilevel, 0);
      g.oy_rel = rh_TF.offset(ilevel, 1);
      g.oz_rel = rh_TF.offset(ilevel, 2);

      // Default output interior is the unpadded rh_TF patch; restrict to rh_Poisson when supplied
      g.out_beg_x = g.pad_x;
      g.out_end_x = g.nx - g.pad_x;
      g.out_beg_y = g.pad_y;
      g.out_end_y = g.ny - g.pad_y;
      g.out_beg_z = g.pad_z;
      g.out_end_z = g.nz - g.pad_z;

      if (rh_Poisson != nullptr && ilevel >= rh_Poisson->levelmin() && ilevel <= rh_Poisson->levelmax())
      {
        auto clamp_bounds = [&](int d, int ox_tf, size_t pad_d, size_t n_d, size_t &beg_out, size_t &end_out)
        {
          const int start_padded = ox_tf - static_cast<int>(pad_d);
          const int p_off = rh_Poisson->offset_abs(ilevel, d);
          const int p_sz = static_cast<int>(rh_Poisson->size(ilevel, d));
          const int b = std::max(static_cast<int>(pad_d), std::min(static_cast<int>(n_d - pad_d), p_off - start_padded));
          const int e = std::max(b, std::min(static_cast<int>(n_d - pad_d), p_off + p_sz - start_padded));
          beg_out = static_cast<size_t>(b);
          end_out = static_cast<size_t>(e);
        };
        clamp_bounds(0, g.ox_abs, g.pad_x, g.nx, g.out_beg_x, g.out_end_x);
        clamp_bounds(1, g.oy_abs, g.pad_y, g.ny, g.out_beg_y, g.out_end_y);
        clamp_bounds(2, g.oz_abs, g.pad_z, g.nz, g.out_beg_z, g.out_end_z);
      }
    }

    g.nzp = 2 * (g.nz / 2 + 1);
    g.lx = {static_cast<double>(g.nx) * g.dx,
            static_cast<double>(g.ny) * g.dx,
            static_cast<double>(g.nz) * g.dx};
    levels.push_back(g);
  }

  return levels;
}

UnitMode parse_unit_mode(const std::string &str)
{
  const std::string low = to_lower(str);
  if (low == "default")
    return UnitMode::Default;
  if (low == "box")
    return UnitMode::Box;
  if (low == "mpc_h" || low == "mpch" || low == "mpc/h")
    return UnitMode::MpcH;
  throw std::runtime_error("Unknown [genetic] units = '" + str + "' (expected default, box, or Mpc_h)");
}

std::array<double, 3> parse_center_to_box(const std::string &str, UnitMode units, double boxlength)
{
  auto c = parse_triple_double(str, "region center");
  if (units == UnitMode::MpcH)
  {
    for (int d = 0; d < 3; ++d)
      c[d] /= boxlength;
  }
  for (int d = 0; d < 3; ++d)
    c[d] = LevelGeometry::wrap_unit(c[d]);
  return c;
}

double convert_size_to_mpch(double val, UnitMode units, double boxlength)
{
  if (units == UnitMode::Box)
    return val * boxlength;
  return val;
}

std::map<std::string, RegionSpec> parse_genetic_regions(const config_file &cf,
                                                        UnitMode units,
                                                        double boxlength)
{
  static const std::set<std::string> valid_region_subkeys = {
      "type", "center", "radius", "semi_axes", "side", "extent",
      "file", "mode", "point_shift", "point_levelmin", "expand_cells"};
  std::set<std::string> names;
  for (const std::string &key : cf.get_keys_in_section("genetic"))
  {
    if (key.compare(0, 7, "region[") == 0)
    {
      const size_t rb = key.find("].");
      if (rb == std::string::npos || rb <= 7 || rb + 2 >= key.size())
        throw std::runtime_error("Malformed [genetic] region key: '" + key + "'");
      const std::string subkey = key.substr(rb + 2);
      if (valid_region_subkeys.find(subkey) == valid_region_subkeys.end())
        throw std::runtime_error("Unknown [genetic] region key: '" + key + "'");
      names.insert(key.substr(7, rb - 7));
    }
  }

  std::map<std::string, RegionSpec> regions;
  for (const std::string &name : names)
  {
    const std::string prefix = "region[" + name + "].";
    if (!cf.contains_key("genetic", prefix + "type"))
      throw std::runtime_error("Missing required key [genetic]/" + prefix + "type");

    RegionSpec spec;
    spec.name = name;
    const std::string type_str = to_lower(cf.get_value<std::string>("genetic", prefix + "type"));
    spec.expand_cells = cf.get_value_safe<size_t>("genetic", prefix + "expand_cells", 0);

    if (type_str == "sphere")
    {
      spec.type = RegionType::Sphere;
      spec.center_box = parse_center_to_box(cf.get_value<std::string>("genetic", prefix + "center"), units, boxlength);
      spec.radius_mpch = convert_size_to_mpch(cf.get_value<double>("genetic", prefix + "radius"), units, boxlength);
      if (spec.radius_mpch <= 0.0)
        throw std::runtime_error("[genetic]/" + prefix + "radius must be positive");
    }
    else if (type_str == "ellipsoid")
    {
      spec.type = RegionType::Ellipsoid;
      spec.center_box = parse_center_to_box(cf.get_value<std::string>("genetic", prefix + "center"), units, boxlength);
      auto axes = parse_triple_double(cf.get_value<std::string>("genetic", prefix + "semi_axes"), prefix + "semi_axes");
      for (int d = 0; d < 3; ++d)
      {
        spec.semi_axes_mpch[d] = convert_size_to_mpch(axes[d], units, boxlength);
        if (spec.semi_axes_mpch[d] <= 0.0)
          throw std::runtime_error("[genetic]/" + prefix + "semi_axes components must be positive");
      }
    }
    else if (type_str == "cube" || type_str == "box")
    {
      spec.type = RegionType::Cube;
      spec.center_box = parse_center_to_box(cf.get_value<std::string>("genetic", prefix + "center"), units, boxlength);
      if (cf.contains_key("genetic", prefix + "side"))
      {
        const double s = convert_size_to_mpch(cf.get_value<double>("genetic", prefix + "side"), units, boxlength);
        spec.extent_mpch = {s, s, s};
      }
      else if (cf.contains_key("genetic", prefix + "extent"))
      {
        auto ext = parse_triple_double(cf.get_value<std::string>("genetic", prefix + "extent"), prefix + "extent");
        for (int d = 0; d < 3; ++d)
          spec.extent_mpch[d] = convert_size_to_mpch(ext[d], units, boxlength);
      }
      else
      {
        throw std::runtime_error("[genetic]/" + prefix + " requires either 'side' or 'extent'");
      }
      for (int d = 0; d < 3; ++d)
        if (spec.extent_mpch[d] <= 0.0)
          throw std::runtime_error("[genetic]/" + prefix + " cube side/extent must be positive");
    }
    else if (type_str == "nearest")
    {
      spec.type = RegionType::Nearest;
      spec.center_box = parse_center_to_box(cf.get_value<std::string>("genetic", prefix + "center"), units, boxlength);
    }
    else if (type_str == "point_file")
    {
      spec.type = RegionType::PointFile;
      spec.point_file = cf.get_value<std::string>("genetic", prefix + "file");
      const std::string mode_str = to_lower(cf.get_value_safe<std::string>("genetic", prefix + "mode", "cells"));
      if (mode_str == "cells")
        spec.point_mode = PointFileMode::Cells;
      else if (mode_str == "convex_hull")
        spec.point_mode = PointFileMode::ConvexHull;
      else
        throw std::runtime_error("Unknown [genetic]/" + prefix + "mode = '" + mode_str + "' (expected cells or convex_hull)");

      if (cf.contains_key("genetic", prefix + "point_shift"))
      {
        spec.has_point_shift = true;
        spec.point_shift = parse_triple_int(cf.get_value<std::string>("genetic", prefix + "point_shift"), prefix + "point_shift");
        spec.point_levelmin = cf.get_value<unsigned>("genetic", prefix + "point_levelmin");
      }
    }
    else
    {
      throw std::runtime_error("Unknown [genetic]/" + prefix + "type = '" + type_str +
                               "' (expected sphere, ellipsoid, cube, nearest, or point_file)");
    }

    regions[name] = spec;
  }

  return regions;
}

FlaggedRegion FlaggedRegion::build(const RegionSpec &spec,
                                   const std::vector<LevelGeometry> &levels,
                                   UnitMode units,
                                   double vfact)
{
  if (levels.empty())
    throw std::runtime_error("FlaggedRegion::build called with empty level hierarchy");

  FlaggedRegion reg;
  reg.name = spec.name;
  reg.flagged_cells.resize(levels.size());

  // Pre-load Lagrangian point coordinates if PointFile (direct whitespace/comment-safe parser)
  std::vector<double> points_box; // flat [x0, y0, z0, x1, y1, z1, ...] in unshifted [0, 1)
  if (spec.type == RegionType::PointFile)
  {
    std::ifstream ifs(spec.point_file);
    if (!ifs)
      throw std::runtime_error("Cannot open point file '" + spec.point_file + "' for genetic region '" + spec.name + "'");

    const double boxlength = levels[0].boxlength;
    size_t expected_cols = 0;
    size_t line_no = 0;
    std::string line;
    while (std::getline(ifs, line))
    {
      ++line_no;
      const size_t hash_pos = line.find('#');
      if (hash_pos != std::string::npos)
        line.erase(hash_pos);

      std::istringstream iss(line);
      std::vector<double> row_vals;
      std::string tok;
      while (iss >> tok)
      {
        size_t pos = 0;
        double val = 0.0;
        try
        {
          val = std::stod(tok, &pos);
        }
        catch (const std::exception &)
        {
          throw std::runtime_error("Non-numeric token '" + tok + "' on line " + std::to_string(line_no) +
                                   " of point file '" + spec.point_file + "'");
        }
        if (pos != tok.size() || !std::isfinite(val))
          throw std::runtime_error("Invalid numeric token '" + tok + "' on line " + std::to_string(line_no) +
                                   " of point file '" + spec.point_file + "'");
        row_vals.push_back(val);
      }
      if (row_vals.empty())
        continue;

      if (expected_cols == 0)
      {
        if (row_vals.size() != 3 && row_vals.size() != 6)
          throw std::runtime_error("Point file '" + spec.point_file + "' must have 3 or 6 columns (got " +
                                   std::to_string(row_vals.size()) + " on line " + std::to_string(line_no) + ")");
        expected_cols = row_vals.size();
        if (expected_cols == 6 && !(vfact * boxlength > 0.0))
          throw std::runtime_error("6-column point file '" + spec.point_file + "' requires positive vfact * boxlength");
      }
      else if (row_vals.size() != expected_cols)
      {
        throw std::runtime_error("Inconsistent column count on line " + std::to_string(line_no) +
                                 " of point file '" + spec.point_file + "' (expected " +
                                 std::to_string(expected_cols) + ", got " + std::to_string(row_vals.size()) + ")");
      }

      for (int d = 0; d < 3; ++d)
      {
        double coord = row_vals[d];
        if (units == UnitMode::MpcH)
          coord /= boxlength;
        if (expected_cols == 6)
          coord -= row_vals[3 + d] / (vfact * boxlength);
        if (spec.has_point_shift)
          coord -= static_cast<double>(spec.point_shift[d]) / static_cast<double>(1ull << spec.point_levelmin);
        points_box.push_back(LevelGeometry::wrap_unit(coord));
      }
    }

    if (points_box.empty())
      throw std::runtime_error("Point file '" + spec.point_file + "' for genetic region '" + spec.name + "' is empty");
  }

  // Optional scale-normalized convex hull built once from periodic fractional box coordinates
  std::unique_ptr<SimpleConvexHull3D> hull;
  if (spec.type == RegionType::PointFile && spec.point_mode == PointFileMode::ConvexHull)
  {
    const size_t npts = points_box.size() / 3;
    if (npts < 4)
      throw std::runtime_error("convex_hull mode for genetic region '" + spec.name +
                               "' requires at least 4 points (got " + std::to_string(npts) + ")");

    hull = std::make_unique<SimpleConvexHull3D>();
    hull->build_from_box_points(points_box);
  }

  for (size_t m = 0; m < levels.size(); ++m)
  {
    const LevelGeometry &g = levels[m];
    std::vector<size_t> &cells = reg.flagged_cells[m];
    const std::array<double, 3> center_mpch{
        spec.center_box[0] * g.boxlength,
        spec.center_box[1] * g.boxlength,
        spec.center_box[2] * g.boxlength};

    const size_t i_beg = g.interior_beg_x();
    const size_t i_end = g.interior_end_x();
    const size_t j_beg = g.interior_beg_y();
    const size_t j_end = g.interior_end_y();
    const size_t k_beg = g.interior_beg_z();
    const size_t k_end = g.interior_end_z();

    if (spec.type == RegionType::Sphere)
    {
      const double r2 = spec.radius_mpch * spec.radius_mpch;
      for (size_t i = i_beg; i < i_end; ++i)
        for (size_t j = j_beg; j < j_end; ++j)
          for (size_t k = k_beg; k < k_end; ++k)
          {
            const auto pos = g.cell_center_mpch_unshifted(i, j, k);
            const double dx = g.wrapped_delta_mpch(pos[0], center_mpch[0]);
            const double dy = g.wrapped_delta_mpch(pos[1], center_mpch[1]);
            const double dz = g.wrapped_delta_mpch(pos[2], center_mpch[2]);
            if (dx * dx + dy * dy + dz * dz < r2)
              cells.push_back(g.linear_index(i, j, k));
          }
    }
    else if (spec.type == RegionType::Ellipsoid)
    {
      const double ia2 = 1.0 / (spec.semi_axes_mpch[0] * spec.semi_axes_mpch[0]);
      const double ib2 = 1.0 / (spec.semi_axes_mpch[1] * spec.semi_axes_mpch[1]);
      const double ic2 = 1.0 / (spec.semi_axes_mpch[2] * spec.semi_axes_mpch[2]);
      for (size_t i = i_beg; i < i_end; ++i)
        for (size_t j = j_beg; j < j_end; ++j)
          for (size_t k = k_beg; k < k_end; ++k)
          {
            const auto pos = g.cell_center_mpch_unshifted(i, j, k);
            const double dx = g.wrapped_delta_mpch(pos[0], center_mpch[0]);
            const double dy = g.wrapped_delta_mpch(pos[1], center_mpch[1]);
            const double dz = g.wrapped_delta_mpch(pos[2], center_mpch[2]);
            if (dx * dx * ia2 + dy * dy * ib2 + dz * dz * ic2 < 1.0)
              cells.push_back(g.linear_index(i, j, k));
          }
    }
    else if (spec.type == RegionType::Cube)
    {
      const double hx = 0.5 * spec.extent_mpch[0];
      const double hy = 0.5 * spec.extent_mpch[1];
      const double hz = 0.5 * spec.extent_mpch[2];
      for (size_t i = i_beg; i < i_end; ++i)
        for (size_t j = j_beg; j < j_end; ++j)
          for (size_t k = k_beg; k < k_end; ++k)
          {
            const auto pos = g.cell_center_mpch_unshifted(i, j, k);
            const double dx = std::fabs(g.wrapped_delta_mpch(pos[0], center_mpch[0]));
            const double dy = std::fabs(g.wrapped_delta_mpch(pos[1], center_mpch[1]));
            const double dz = std::fabs(g.wrapped_delta_mpch(pos[2], center_mpch[2]));
            if (dx < hx && dy < hy && dz < hz)
              cells.push_back(g.linear_index(i, j, k));
          }
    }
    else if (spec.type == RegionType::Nearest)
    {
      double best_d2 = std::numeric_limits<double>::max();
      size_t best_idx = 0;
      bool found = false;
      for (size_t i = i_beg; i < i_end; ++i)
        for (size_t j = j_beg; j < j_end; ++j)
          for (size_t k = k_beg; k < k_end; ++k)
          {
            const auto pos = g.cell_center_mpch_unshifted(i, j, k);
            const double dx = g.wrapped_delta_mpch(pos[0], center_mpch[0]);
            const double dy = g.wrapped_delta_mpch(pos[1], center_mpch[1]);
            const double dz = g.wrapped_delta_mpch(pos[2], center_mpch[2]);
            const double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2)
            {
              best_d2 = d2;
              best_idx = g.linear_index(i, j, k);
              found = true;
            }
          }
      if (found)
        cells.push_back(best_idx);
    }
    else if (spec.type == RegionType::PointFile)
    {
      if (spec.point_mode == PointFileMode::Cells)
      {
        const size_t npts = points_box.size() / 3;
        size_t n_outside = 0;
        for (size_t p = 0; p < npts; ++p)
        {
          size_t ci = 0, cj = 0, ck = 0;
          std::array<double, 3> pt{{points_box[3 * p], points_box[3 * p + 1], points_box[3 * p + 2]}};
          if (g.point_box_unshifted_to_cell(pt, ci, cj, ck))
            cells.push_back(g.linear_index(ci, cj, ck));
          else
            ++n_outside;
        }
        if (n_outside > 0 && m == levels.size() - 1)
        {
          music::wlog << "WARNING [genetic]: " << n_outside << " of " << npts
                      << " points in '" << spec.point_file << "' fell outside the level "
                      << g.level << " patch interior." << std::endl;
        }
        std::sort(cells.begin(), cells.end());
        cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
      }
      else // ConvexHull
      {
        for (size_t i = i_beg; i < i_end; ++i)
          for (size_t j = j_beg; j < j_end; ++j)
            for (size_t k = k_beg; k < k_end; ++k)
            {
              const auto pos_box = g.cell_center_box_unshifted(i, j, k);
              if (hull->contains_box(pos_box))
                cells.push_back(g.linear_index(i, j, k));
            }
      }
    }

    if (spec.expand_cells > 0)
      dilate_flagged_cells(cells, g, spec.expand_cells);

    check_boundary_safety(spec.name, cells, g);
  }

  if (reg.flagged_cells.back().empty())
  {
    throw std::runtime_error("Genetic region '" + spec.name + "' flagged 0 cells on finest level " +
                             std::to_string(levels.back().level) +
                             ". Check coordinates, units, and zoom region bounds.");
  }

  return reg;
}

std::array<double, 3> FlaggedRegion::wrapped_centroid_mpch(size_t m, const LevelGeometry &geom) const
{
  const auto &cells = flagged_cells[m];
  if (cells.empty())
    return {0.0, 0.0, 0.0};

  // Circular mean per axis handles arbitrary periodic boundary crossings cleanly
  std::array<double, 3> sum_sin{{0.0, 0.0, 0.0}};
  std::array<double, 3> sum_cos{{0.0, 0.0, 0.0}};
  const double two_pi_over_L = 2.0 * M_PI / geom.boxlength;

  for (size_t idx : cells)
  {
    size_t i = 0, j = 0, k = 0;
    geom.coords_from_linear_index(idx, i, j, k);
    const auto pos = geom.cell_center_mpch_unshifted(i, j, k);
    for (int d = 0; d < 3; ++d)
    {
      const double theta = pos[d] * two_pi_over_L;
      sum_sin[d] += std::sin(theta);
      sum_cos[d] += std::cos(theta);
    }
  }

  std::array<double, 3> anchor{{0.0, 0.0, 0.0}};
  for (int d = 0; d < 3; ++d)
  {
    double angle = std::atan2(sum_sin[d], sum_cos[d]);
    if (angle < 0.0)
      angle += 2.0 * M_PI;
    anchor[d] = angle / two_pi_over_L;
  }

  // Unwrap relative to the periodic-safe circular-mean anchor so the true arithmetic
  // center of mass satisfies sum_i wrapped_delta(q_i, centroid) == 0 to machine precision.
  std::array<double, 3> sum_rel{{0.0, 0.0, 0.0}};
  for (size_t idx : cells)
  {
    size_t i = 0, j = 0, k = 0;
    geom.coords_from_linear_index(idx, i, j, k);
    const auto pos = geom.cell_center_mpch_unshifted(i, j, k);
    for (int d = 0; d < 3; ++d)
      sum_rel[d] += geom.wrapped_delta_mpch(pos[d], anchor[d]);
  }

  std::array<double, 3> centroid{{0.0, 0.0, 0.0}};
  const double inv_n = 1.0 / static_cast<double>(cells.size());
  for (int d = 0; d < 3; ++d)
    centroid[d] = LevelGeometry::wrap_unit((anchor[d] + sum_rel[d] * inv_n) / geom.boxlength) * geom.boxlength;
  return centroid;
}

double FlaggedRegion::approximate_extent_mpch(size_t m, const LevelGeometry &geom) const
{
  const auto &cells = flagged_cells[m];
  if (cells.empty())
    return 0.0;
  const auto c = wrapped_centroid_mpch(m, geom);
  std::array<double, 3> lo{{0.0, 0.0, 0.0}};
  std::array<double, 3> hi{{0.0, 0.0, 0.0}};
  bool first = true;
  for (size_t idx : cells)
  {
    size_t i = 0, j = 0, k = 0;
    geom.coords_from_linear_index(idx, i, j, k);
    const auto pos = geom.cell_center_mpch_unshifted(i, j, k);
    for (int d = 0; d < 3; ++d)
    {
      const double rel = geom.wrapped_delta_mpch(pos[d], c[d]);
      if (first)
      {
        lo[d] = hi[d] = rel;
      }
      else
      {
        if (rel < lo[d])
          lo[d] = rel;
        if (rel > hi[d])
          hi[d] = rel;
      }
    }
    first = false;
  }
  return std::max({hi[0] - lo[0] + geom.dx, hi[1] - lo[1] + geom.dx, hi[2] - lo[2] + geom.dx});
}

} // namespace genetic
