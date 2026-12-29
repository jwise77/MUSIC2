#!/usr/bin/env python3
"""
End-to-end verification suite for MUSIC2 genetic modifications.
Runs the compiled MUSIC binary with generic HDF5 output and verifies realized
density, potential, velocity, angular momentum, and high-pass filtered variance
fields on both unigrid and multi-level zoom setups.
"""

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import h5py
import numpy as np


def run_music(music_bin, conf_text, workdir, expect_ok=True):
    conf_path = os.path.join(workdir, "test.conf")
    with open(conf_path, "w") as f:
        f.write(conf_text)
    env = os.environ.copy()
    env.pop("OMP_PLACES", None)
    env["OMP_PROC_BIND"] = "false"
    env.setdefault("OMP_NUM_THREADS", "4")
    proc = subprocess.run(
        [music_bin, conf_path],
        cwd=workdir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if expect_ok and proc.returncode != 0:
        raise RuntimeError(f"MUSIC failed (rc={proc.returncode}):\n{proc.stdout[-3000:]}")
    if not expect_ok and proc.returncode == 0:
        raise RuntimeError(f"Expected MUSIC to fail, but it exited 0:\n{proc.stdout[-1500:]}")
    return proc.stdout


def load_generic_interior(h5file, dset_name, expected_n=None):
    """Load a dataset from MUSIC2 generic HDF5 output, stripping nbnd ghost cells if present."""
    arr = h5file[dset_name][:]
    if expected_n is not None and arr.shape[0] > expected_n:
        nb = (arr.shape[0] - expected_n) // 2
        return arr[nb:-nb, nb:-nb, nb:-nb]
    return arr


def sphere_mask_periodic(n, boxlength, center_box, radius_mpch):
    coords = (np.arange(n) + 0.5) / n * boxlength
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")
    c = np.asarray(center_box) * boxlength
    dx = (x - c[0] + 0.5 * boxlength) % boxlength - 0.5 * boxlength
    dy = (y - c[1] + 0.5 * boxlength) % boxlength - 0.5 * boxlength
    dz = (z - c[2] + 0.5 * boxlength) % boxlength - 0.5 * boxlength
    return (dx * dx + dy * dy + dz * dz) < (radius_mpch * radius_mpch)


def highpass_fermi_variance(delta, mask, boxlength_or_dx, filter_scale, is_dx=False):
    nx, ny, nz = delta.shape
    dx = boxlength_or_dx if is_dx else (boxlength_or_dx / nx)
    k_cut = 2.0 * math.pi / filter_scale
    temp = 0.1 * k_cut
    kx = np.fft.fftfreq(nx, d=dx) * 2.0 * math.pi
    ky = np.fft.fftfreq(ny, d=dx) * 2.0 * math.pi
    kz = np.fft.rfftfreq(nz, d=dx) * 2.0 * math.pi
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    kmag = np.sqrt(KX * KX + KY * KY + KZ * KZ)
    arg = np.clip((kmag - k_cut) / temp, -60.0, 60.0)
    H = 1.0 / (1.0 + np.exp(-arg))

    w_delta = np.where(mask, delta, 0.0)
    hp = np.fft.irfftn(np.fft.rfftn(w_delta) * H, s=delta.shape, axes=(0, 1, 2))
    vals = hp[mask]
    return float(np.mean((vals - np.mean(vals)) ** 2))


def parse_mod_summary(log_text):
    """Extract {idx: (before, target, after)} from MUSIC genetic summary log."""
    out = {}
    pat = re.compile(
        r"mod\[(\d+)\].*?before=([+-]?[0-9.eE+-]+)\s+target=([+-]?[0-9.eE+-]+)\s+after=([+-]?[0-9.eE+-]+)"
    )
    for m in pat.finditer(log_text):
        out[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return out


BASE_UNIGRID = """
[setup]
boxlength       = 64.0
zstart          = 50.0
levelmin        = 5
levelmax        = 5
padding         = 4
overlap         = 4
baryons         = no
use_2LPT        = no

[cosmology]
Omega_m         = 0.3089
Omega_L         = 0.6911
Omega_b         = 0.0486
H0              = 67.74
sigma_8         = 0.8159
n_s             = 0.9667
transfer        = eisenstein

[random]
seed[5]         = 12345

[poisson]
grad_order      = 4
laplace_order   = 4

[output]
format          = generic
filename        = out.hdf5
"""


def test_unigrid_regression_and_dry_run(music_bin, root):
    print("[E2E 1/7] Unigrid baseline regression & dry_run...")
    d0 = os.path.join(root, "uni_base")
    d1 = os.path.join(root, "uni_disabled")
    d2 = os.path.join(root, "uni_dryrun")
    for d in (d0, d1, d2):
        os.makedirs(d)

    # Pin NumThreads=1 for exact bit-identity (avoids 1-ULP OpenMP reduction reordering)
    base_1t = BASE_UNIGRID + "\n[execution]\nNumThreads = 1\n"
    run_music(music_bin, base_1t, d0)
    run_music(music_bin, base_1t + "\n[genetic]\nenabled = no\n", d1)

    with h5py.File(os.path.join(d0, "out.hdf5"), "r") as f0, h5py.File(os.path.join(d1, "out.hdf5"), "r") as f1:
        rho0 = f0["level_005_DM_rho"][:]
        rho1 = f1["level_005_DM_rho"][:]
        assert np.array_equal(rho0, rho1), "enabled=no must be bit-identical to baseline!"

    dry_conf = BASE_UNIGRID + """
[genetic]
enabled = yes
dry_run = yes
region[halo].type = sphere
region[halo].center = 0.5, 0.5, 0.5
region[halo].radius = 10.0
calculate = overdensity@halo, vx@halo, Lz@halo
mod[0].region = halo
mod[0].quantity = overdensity
mod[0].type = relative
mod[0].target = 1.5
"""
    out = run_music(music_bin, dry_conf, d2)
    assert not os.path.exists(os.path.join(d2, "out.hdf5")), "dry_run=yes must not write output HDF5!"
    assert "Delta chi^2 (total)" in out, "dry_run must report Delta chi^2"
    mods = parse_mod_summary(out)
    assert 0 in mods, "dry_run must report mod[0]"
    before, target, after = mods[0]
    assert abs(after - target) <= 1e-6 * max(1.0, abs(target)), f"dry_run mod[0] mismatch: {mods[0]}"


def test_unigrid_linear_scalar_and_z0(music_bin, root):
    print("[E2E 2/7] Unigrid simultaneous overdensity + linear_z0 + potential...")
    d0 = os.path.join(root, "uni_base")
    with h5py.File(os.path.join(d0, "out.hdf5"), "r") as f0:
        rho0 = load_generic_interior(f0, "level_005_DM_rho", 32)

    mask_in = sphere_mask_periodic(32, 64.0, (0.5, 0.5, 0.5), 8.0)
    mask_env = sphere_mask_periodic(32, 64.0, (0.5, 0.5, 0.5), 16.0)
    mean_in_0 = float(np.mean(rho0[mask_in]))
    mean_env_0 = float(np.mean(rho0[mask_env]))

    d = os.path.join(root, "uni_scalar")
    os.makedirs(d)
    conf = BASE_UNIGRID + """
[genetic]
enabled = yes
region[inner].type = sphere
region[inner].center = 0.5, 0.5, 0.5
region[inner].radius = 8.0
region[env].type = sphere
region[env].center = 0.5, 0.5, 0.5
region[env].radius = 16.0
mod[0].region = inner
mod[0].quantity = overdensity
mod[0].type = relative
mod[0].target = 1.75
mod[1].region = env
mod[1].quantity = overdensity
mod[1].type = relative
mod[1].target = 1.0
"""
    run_music(music_bin, conf, d)
    with h5py.File(os.path.join(d, "out.hdf5"), "r") as fm:
        rho = load_generic_interior(fm, "level_005_DM_rho", 32)
    mean_in = float(np.mean(rho[mask_in]))
    mean_env = float(np.mean(rho[mask_env]))
    assert abs(mean_in - 1.75 * mean_in_0) < 1e-5 * max(1.0, abs(mean_in_0)), (
        f"Inner overdensity mismatch: got {mean_in}, expected {1.75 * mean_in_0}"
    )
    assert abs(mean_env - mean_env_0) < 1e-5 * max(1.0, abs(mean_env_0)), (
        f"Env overdensity mismatch: got {mean_env}, expected {mean_env_0}"
    )

    # Also test linear_z0 = yes with absolute target = 1.686
    d_z0 = os.path.join(root, "uni_z0")
    os.makedirs(d_z0)
    conf_z0 = BASE_UNIGRID + """
[genetic]
enabled = yes
linear_z0 = yes
region[inner].type = sphere
region[inner].center = 0.5, 0.5, 0.5
region[inner].radius = 8.0
mod[0].region = inner
mod[0].quantity = overdensity
mod[0].type = absolute
mod[0].target = 1.686
"""
    out_z0 = run_music(music_bin, conf_z0, d_z0)
    mods = parse_mod_summary(out_z0)
    assert abs(mods[0][2] - 1.686) < 1e-5, f"linear_z0 target mismatch: {mods[0]}"


def test_unigrid_kinematic(music_bin, root):
    print("[E2E 3/7] Unigrid kinematic modifications (vx, vy, Lz)...")
    d = os.path.join(root, "uni_kin")
    os.makedirs(d)
    conf = BASE_UNIGRID + """
[genetic]
enabled = yes
region[halo].type = ellipsoid
region[halo].center = 0.5, 0.5, 0.5
region[halo].semi_axes = 12.0, 9.0, 7.0
mod[0].region = halo
mod[0].quantity = vx
mod[0].type = absolute
mod[0].target = 0.0
mod[1].region = halo
mod[1].quantity = vy
mod[1].type = absolute
mod[1].target = 50.0
mod[2].region = halo
mod[2].quantity = Lz
mod[2].type = absolute
mod[2].target = 300.0
"""
    out = run_music(music_bin, conf, d)
    mods = parse_mod_summary(out)
    assert abs(mods[0][2] - 0.0) < 1e-6, f"vx log mismatch: {mods[0]}"
    assert abs(mods[1][2] - 50.0) < 1e-4, f"vy log mismatch: {mods[1]}"
    assert abs(mods[2][2] - 300.0) < 1e-3, f"Lz log mismatch: {mods[2]}"

    # Cross-check against MUSIC2's actual HDF5 GridVelocities (unigrid uses k-space gradient, close to FD4)
    n, L = 32, 64.0
    coords = (np.arange(n) + 0.5) / n * L
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")
    dx = (x - 32.0 + 32.0) % L - 32.0
    dy = (y - 32.0 + 32.0) % L - 32.0
    dz = (z - 32.0 + 32.0) % L - 32.0
    mask = (dx / 12.0) ** 2 + (dy / 9.0) ** 2 + (dz / 7.0) ** 2 < 1.0

    with h5py.File(os.path.join(d, "out.hdf5"), "r") as fm:
        # MUSIC generic output stores velocity in box-length units: v_phys [km/s] = L * v_grid
        vx = load_generic_interior(fm, "level_005_DM_vx", 32) * L
        vy = load_generic_interior(fm, "level_005_DM_vy", 32) * L

    mean_vx = float(np.mean(vx[mask]))
    mean_vy = float(np.mean(vy[mask]))
    # Spectral velocity operator +i*k_d/k^2 matches unigrid fft_poisson_plugin::gradient to machine precision
    assert abs(mean_vx) < 1e-3, f"Realized HDF5 vx too far from 0: {mean_vx} km/s"
    assert abs(mean_vy - 50.0) < 1e-3, f"Realized HDF5 vy too far from 50: {mean_vy} km/s"
    mean_Lz = float(np.mean(dx[mask] * vy[mask] - dy[mask] * vx[mask]))
    assert abs(mean_Lz - 300.0) < 1e-2, f"Realized HDF5 Lz too far from 300: {mean_Lz} Mpc/h km/s"


def test_unigrid_quadratic_variance(music_bin, root):
    print("[E2E 4/7] Unigrid quadratic filtered variance at fixed overdensity...")
    d0 = os.path.join(root, "uni_base")
    with h5py.File(os.path.join(d0, "out.hdf5"), "r") as f0:
        rho0 = load_generic_interior(f0, "level_005_DM_rho", 32)

    mask = sphere_mask_periodic(32, 64.0, (0.5, 0.5, 0.5), 14.0)
    od0 = float(np.mean(rho0[mask]))
    var0 = highpass_fermi_variance(rho0, mask, 64.0, 8.0)

    d = os.path.join(root, "uni_var")
    os.makedirs(d)
    conf = BASE_UNIGRID + """
[genetic]
enabled = yes
variance_steps = 10
variance_precision = 0.001
region[halo].type = sphere
region[halo].center = 0.5, 0.5, 0.5
region[halo].radius = 14.0
mod[0].region = halo
mod[0].quantity = overdensity
mod[0].type = relative
mod[0].target = 1.0
mod[1].region = halo
mod[1].quantity = variance
mod[1].type = relative
mod[1].target = 1.6
mod[1].filtering_scale = 8.0
"""
    run_music(music_bin, conf, d)
    with h5py.File(os.path.join(d, "out.hdf5"), "r") as fm:
        rho = load_generic_interior(fm, "level_005_DM_rho", 32)

    od1 = float(np.mean(rho[mask]))
    var1 = highpass_fermi_variance(rho, mask, 64.0, 8.0)
    assert abs(od1 - od0) < 1e-5 * max(1.0, abs(od0)), f"Overdensity drifted during variance mod: {od0} -> {od1}"
    assert abs(var1 - 1.6 * var0) < 0.003 * (1.6 * var0), f"Realized HDF5 variance mismatch: got {var1}, expected {1.6 * var0}"


def parse_poisson_level_geometry(log_text, level):
    """Parse (offset_abs[3], size[3], shift_levelmin[3]) from MUSIC stdout '- Grid structure:' block."""
    m_shift = re.search(r"Domain will be shifted by \(\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\)", log_text)
    shift = tuple(int(m_shift.group(i)) for i in (1, 2, 3)) if m_shift else (0, 0, 0)
    m_g = re.search(r"-\s*Grid structure:(.*?)-------------------------------------------------------------------------------", log_text, re.S)
    if not m_g:
        raise RuntimeError("Could not locate '- Grid structure:' in MUSIC stdout")
    pat = re.compile(
        r"Level\s+(\d+)\s*:\s*offset\s*=\s*\(\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\)\s*"
        r"size\s*=\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)"
    )
    levels = {}
    for m in pat.finditer(m_g.group(1)):
        lvl = int(m.group(1))
        rel_off = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
        sz = (int(m.group(5)), int(m.group(6)), int(m.group(7)))
        levels[lvl] = (rel_off, sz)
    if level not in levels:
        raise RuntimeError(f"Could not parse level {level} from Grid structure (found {sorted(levels.keys())})")
    off_abs = [0, 0, 0]
    for lvl in sorted(levels.keys()):
        rel_off, sz = levels[lvl]
        if lvl == min(levels.keys()):
            off_abs = [0, 0, 0]
        else:
            off_abs = [2 * (off_abs[d] + rel_off[d]) for d in range(3)]
        if lvl == level:
            return tuple(off_abs), sz, shift
    raise RuntimeError(f"Level {level} not reached")


def test_multilevel_zoom_baryons_2lpt_pointfile(music_bin, root):
    print("[E2E 5/7] Multi-level zoom (levels 5..7) with shift, point_file, quantitative HDF5 rho/vx/var, baryons & 2LPT...")
    # Write a point_file clustered around unshifted (0.28, 0.68, 0.42) to exercise non-zero shift_x/y/z
    pt_file = os.path.join(root, "halo_pts.txt")
    cx, cy, cz = 0.28, 0.68, 0.42
    pts = []
    for dx in (-0.015, 0.0, 0.015):
        for dy in (-0.015, 0.0, 0.015):
            for dz in (-0.015, 0.0, 0.015):
                pts.append((cx + dx, cy + dy, cz + dz))
    with open(pt_file, "w") as f:
        for p in pts:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")

    zoom_conf = f"""
[setup]
boxlength       = 64.0
zstart          = 50.0
levelmin        = 5
levelmax        = 7
padding         = 6
overlap         = 4
ref_center      = {cx}, {cy}, {cz}
ref_extent      = 0.25, 0.25, 0.25
align_top       = no
baryons         = yes
use_2LPT        = yes

[cosmology]
Omega_m         = 0.3089
Omega_L         = 0.6911
Omega_b         = 0.0486
H0              = 67.74
sigma_8         = 0.8159
n_s             = 0.9667
transfer        = eisenstein

[random]
seed[5]         = 11111
seed[6]         = 22222
seed[7]         = 33333

[output]
format          = generic
filename        = zoom_out.hdf5

[genetic]
enabled            = yes
variance_steps     = 10
variance_precision = 0.002
region[halo].type         = point_file
region[halo].file         = {pt_file}
region[halo].mode         = convex_hull
region[halo].expand_cells = 1
region[env].type          = sphere
region[env].center        = {cx}, {cy}, {cz}
region[env].radius        = 4.5
calculate                 = Lz@halo
mod[0].region             = halo
mod[0].quantity           = overdensity
mod[0].type               = relative
mod[0].target             = 1.4
mod[1].region             = env
mod[1].quantity           = overdensity
mod[1].type               = relative
mod[1].target             = 1.0
mod[2].region             = halo
mod[2].quantity           = vx
mod[2].type               = absolute
mod[2].target             = 40.0
mod[3].region             = halo
mod[3].quantity           = variance
mod[3].type               = relative
mod[3].target             = 0.75
mod[3].filtering_scale    = 1.5
"""
    d = os.path.join(root, "zoom_run")
    d_base = os.path.join(root, "zoom_base")
    os.makedirs(d)
    os.makedirs(d_base)
    run_music(music_bin, zoom_conf.replace("enabled            = yes", "enabled            = no"), d_base)
    out = run_music(music_bin, zoom_conf, d)
    mods = parse_mod_summary(out)
    assert len(mods) == 4, f"Expected 4 zoom mod summaries, got {mods}"
    for idx in (0, 1, 2):
        _, target, after = mods[idx]
        assert abs(after - target) <= 1e-6 * max(1.0, abs(target)), f"Zoom linear mod[{idx}] mismatch: {mods[idx]}"
    _, v_target, v_after = mods[3]
    assert abs(v_after - v_target) <= 0.003 * abs(v_target), f"Zoom variance mod[3] mismatch: {mods[3]}"
    assert os.path.exists(os.path.join(d, "zoom_out.hdf5")), "Zoom HDF5 output was not written"

    # Quantitative verification on realized level_007_DM_rho & level_007_DM_vx over the exact flagged halo mask
    off7, sz7, shift5 = parse_poisson_level_geometry(out, 7)
    L = 64.0
    n7 = 1 << 7
    rshift = tuple(-s / float(1 << 5) for s in shift5)
    gi = (np.arange(sz7[0]) + off7[0] + 0.5) / n7
    gj = (np.arange(sz7[1]) + off7[1] + 0.5) / n7
    gk = (np.arange(sz7[2]) + off7[2] + 0.5) / n7
    ux = (gi + rshift[0]) % 1.0
    uy = (gj + rshift[1]) % 1.0
    uz = (gk + rshift[2]) % 1.0
    UX, UY, UZ = np.meshgrid(ux, uy, uz, indexing="ij")
    dx_b = (UX - cx + 0.5) % 1.0 - 0.5
    dy_b = (UY - cy + 0.5) % 1.0 - 0.5
    dz_b = (UZ - cz + 0.5) % 1.0 - 0.5
    # Exact convex_hull of the 3x3x3 cube [-0.015, 0.015]^3 dilated by 1 cell on level 7
    core_mask = (np.abs(dx_b) <= 0.015 + 1e-11) & (np.abs(dy_b) <= 0.015 + 1e-11) & (np.abs(dz_b) <= 0.015 + 1e-11)
    halo_mask = core_mask.copy()
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            for sz_i in (-1, 0, 1):
                if sx == 0 and sy == 0 and sz_i == 0:
                    continue
                src_x = slice(max(0, -sx), sz7[0] - max(0, sx))
                dst_x = slice(max(0, sx), sz7[0] - max(0, -sx))
                src_y = slice(max(0, -sy), sz7[1] - max(0, sy))
                dst_y = slice(max(0, sy), sz7[1] - max(0, -sy))
                src_z = slice(max(0, -sz_i), sz7[2] - max(0, sz_i))
                dst_z = slice(max(0, sz_i), sz7[2] - max(0, -sz_i))
                halo_mask[dst_x, dst_y, dst_z] |= core_mask[src_x, src_y, src_z]

    env_mask = ((dx_b * L) ** 2 + (dy_b * L) ** 2 + (dz_b * L) ** 2) < (4.5 ** 2)

    with h5py.File(os.path.join(d_base, "zoom_out.hdf5"), "r") as fb, h5py.File(os.path.join(d, "zoom_out.hdf5"), "r") as fz:
        assert "level_007_DM_rho" in fz and "level_007_BA_rho" in fz, "Expected both DM and baryon finest zoom grids"
        rho_dm_0 = fb["level_007_DM_rho"][4:-4, 4:-4, 4:-4]
        rho_dm_1 = fz["level_007_DM_rho"][4:-4, 4:-4, 4:-4]
        rho_ba_1 = fz["level_007_BA_rho"][4:-4, 4:-4, 4:-4]
        vx_dm_1 = fz["level_007_DM_vx"][4:-4, 4:-4, 4:-4] * L
        assert rho_dm_1.shape == sz7, f"Unexpected level_007 shape {rho_dm_1.shape} vs {sz7}"
        assert np.all(np.isfinite(rho_dm_1)), "Non-finite DM density in zoom output"
        assert np.all(np.isfinite(rho_ba_1)), "Non-finite baryon density in zoom output"

        # 1. Verify realized halo overdensity matches 1.4x baseline and env overdensity holds fixed
        od_halo_0 = float(np.mean(rho_dm_0[halo_mask]))
        od_halo_1 = float(np.mean(rho_dm_1[halo_mask]))
        od_env_0 = float(np.mean(rho_dm_0[env_mask]))
        od_env_1 = float(np.mean(rho_dm_1[env_mask]))
        assert abs(od_halo_1 - 1.4 * od_halo_0) < 0.02 * abs(1.4 * od_halo_0), (
            f"Zoom realized halo overdensity mismatch: got {od_halo_1}, expected {1.4 * od_halo_0}"
        )
        assert abs(od_env_1 - od_env_0) < 0.02 * max(1e-3, abs(od_env_0)), (
            f"Zoom realized env overdensity drifted: {od_env_0} -> {od_env_1}"
        )

        # 2. Verify realized zoom velocity matches target 40.0 km/s within ~2.5% (regression guard for C1!)
        vx_halo_1 = float(np.mean(vx_dm_1[halo_mask]))
        assert abs(vx_halo_1 - 40.0) < 1.5, (
            f"Zoom realized HDF5 level_007_DM_vx mismatch (C1 regression): got {vx_halo_1:.3f} km/s, target 40.0 km/s"
        )

        # 3. Verify realized small-scale high-pass variance over halo dropped to ~0.75x baseline
        dx7 = L / n7
        var_halo_0 = highpass_fermi_variance(rho_dm_0, halo_mask, dx7, 1.5, is_dx=True)
        var_halo_1 = highpass_fermi_variance(rho_dm_1, halo_mask, dx7, 1.5, is_dx=True)
        assert abs(var_halo_1 / var_halo_0 - 0.75) < 0.05, (
            f"Zoom realized halo high-pass variance ratio mismatch: got {var_halo_1 / var_halo_0:.4f}, expected 0.75"
        )

    # Also verify [random] disk_cached=yes persistence & restart=yes reload (I3)
    restart_conf = zoom_conf.replace("enabled            = yes", "enabled            = no").replace(
        "seed[5]         = 11111", "restart         = yes\nseed[5]         = 11111"
    ).replace("filename        = zoom_out.hdf5", "filename        = zoom_restart.hdf5")
    run_music(music_bin, restart_conf, d)
    with h5py.File(os.path.join(d, "zoom_out.hdf5"), "r") as fz, h5py.File(os.path.join(d, "zoom_restart.hdf5"), "r") as fr:
        rho_orig = fz["level_007_DM_rho"][4:-4, 4:-4, 4:-4]
        rho_rest = fr["level_007_DM_rho"][4:-4, 4:-4, 4:-4]
        assert np.allclose(rho_orig, rho_rest, rtol=1e-6, atol=1e-7), (
            "restart=yes did not reload genetically modified disk_cached wnoise_*.bin!"
        )


def test_panphasia_and_validation_errors(music_bin, root):
    print("[E2E 6/7] Verify clean errors for PANPHASIA, WhiteNoiseOnly, and unknown [genetic] keys...")
    d = os.path.join(root, "panphasia_err")
    os.makedirs(d)
    conf = BASE_UNIGRID.replace("seed[5]         = 12345",
                                "generator = PANPHASIA\ndescriptor = [Panph1,L10,(800,224,576),S9,CH1564365824,MXXL]") + """
[genetic]
enabled = yes
region[halo].type = sphere
region[halo].center = 0.5, 0.5, 0.5
region[halo].radius = 8.0
mod[0].region = halo
mod[0].quantity = overdensity
mod[0].type = relative
mod[0].target = 1.2
"""
    out = run_music(music_bin, conf, d, expect_ok=False)
    assert "generator = MUSIC" in out, f"Expected clear PANPHASIA error message, got:\n{out[-1000:]}"

    # WhiteNoiseOnly + genetic enabled must fail cleanly (I2)
    d_wno = os.path.join(root, "wno_err")
    os.makedirs(d_wno)
    conf_wno = BASE_UNIGRID.replace("use_2LPT        = no", "use_2LPT        = no\nWhiteNoiseOnly  = yes") + """
[genetic]
enabled = yes
region[halo].type = sphere
region[halo].center = 0.5, 0.5, 0.5
region[halo].radius = 8.0
mod[0].region = halo
mod[0].quantity = overdensity
mod[0].type = relative
mod[0].target = 1.2
"""
    out_wno = run_music(music_bin, conf_wno, d_wno, expect_ok=False)
    assert "WhiteNoiseOnly" in out_wno, f"Expected clear WhiteNoiseOnly error, got:\n{out_wno[-1000:]}"

    # Unknown [genetic] key must fail cleanly (C6)
    d_badkey = os.path.join(root, "badkey_err")
    os.makedirs(d_badkey)
    conf_badkey = BASE_UNIGRID + """
[genetic]
enabled = yes
dry_run = yes
region[halo].type = sphere
region[halo].center = 0.5, 0.5, 0.5
region[halo].radius = 8.0
mod[1].region = halo
mod[1].quantity = overdensity
mod[1].type = relative
mod[1].target = 1.2
mod[1].filter_scale = 2.0
"""
    out_badkey = run_music(music_bin, conf_badkey, d_badkey, expect_ok=False)
    assert "Unknown [genetic]" in out_badkey, f"Expected unknown key error, got:\n{out_badkey[-1000:]}"


def test_noncontiguous_mod_and_4level_zoom_vx(music_bin, root):
    print("[E2E 7/7] Non-contiguous mod[1] (no mod[0]) & 4-level zoom vx accuracy check (C1/C6)...")
    d = os.path.join(root, "zoom4_run")
    os.makedirs(d)
    conf = """
[setup]
boxlength       = 64.0
zstart          = 50.0
levelmin        = 5
levelmax        = 8
padding         = 6
overlap         = 4
ref_center      = 0.5, 0.5, 0.5
ref_extent      = 0.15, 0.15, 0.15
align_top       = no
baryons         = no
use_2LPT        = no

[cosmology]
Omega_m         = 0.3089
Omega_L         = 0.6911
Omega_b         = 0.0486
H0              = 67.74
sigma_8         = 0.8159
n_s             = 0.9667
transfer        = eisenstein

[random]
seed[5]         = 55555
seed[6]         = 66666
seed[7]         = 77777
seed[8]         = 88888

[poisson]
grad_order      = 4
laplace_order   = 4

[output]
format          = generic
filename        = zoom4_out.hdf5

[genetic]
enabled         = yes
region[halo].type   = sphere
region[halo].center = 0.5, 0.5, 0.5
region[halo].radius = 1.5
# Intentionally omit mod[0] to verify non-contiguous 1-indexed mod[1] works (C6)
mod[1].region   = halo
mod[1].quantity = vx
mod[1].type     = absolute
mod[1].target   = 60.0
"""
    out = run_music(music_bin, conf, d)
    mods = parse_mod_summary(out)
    assert 1 in mods, f"Non-contiguous mod[1] was skipped! Summary: {mods}"
    assert abs(mods[1][2] - 60.0) < 1e-4, f"4-level zoom mod[1] log mismatch: {mods[1]}"

    off8, sz8, shift5 = parse_poisson_level_geometry(out, 8)
    L = 64.0
    n8 = 1 << 8
    rshift = tuple(-s / float(1 << 5) for s in shift5)
    gi = (np.arange(sz8[0]) + off8[0] + 0.5) / n8
    gj = (np.arange(sz8[1]) + off8[1] + 0.5) / n8
    gk = (np.arange(sz8[2]) + off8[2] + 0.5) / n8
    UX, UY, UZ = np.meshgrid((gi + rshift[0]) % 1.0, (gj + rshift[1]) % 1.0, (gk + rshift[2]) % 1.0, indexing="ij")
    dx_m = ((UX - 0.5 + 0.5) % 1.0 - 0.5) * L
    dy_m = ((UY - 0.5 + 0.5) % 1.0 - 0.5) * L
    dz_m = ((UZ - 0.5 + 0.5) % 1.0 - 0.5) * L
    mask8 = (dx_m ** 2 + dy_m ** 2 + dz_m ** 2) < (1.5 ** 2)

    with h5py.File(os.path.join(d, "zoom4_out.hdf5"), "r") as f4:
        vx8 = f4["level_008_DM_vx"][4:-4, 4:-4, 4:-4] * L
    vx_mean = float(np.mean(vx8[mask8]))
    # Previously failed at 46.88 km/s (-21.9% error) under C1; now must agree within ~3% (<= 2.0 km/s)!
    assert abs(vx_mean - 60.0) < 2.0, (
        f"4-level zoom realized HDF5 level_008_DM_vx mismatch (C1 regression): got {vx_mean:.3f} km/s, target 60.0 km/s"
    )


def main():
    if len(sys.argv) < 2:
        print("Usage: test_genetic_e2e.py /path/to/MUSIC", file=sys.stderr)
        sys.exit(2)
    music_bin = os.path.abspath(sys.argv[1])
    root = tempfile.mkdtemp(prefix="music2_genetic_e2e_")
    try:
        test_unigrid_regression_and_dry_run(music_bin, root)
        test_unigrid_linear_scalar_and_z0(music_bin, root)
        test_unigrid_kinematic(music_bin, root)
        test_unigrid_quadratic_variance(music_bin, root)
        test_multilevel_zoom_baryons_2lpt_pointfile(music_bin, root)
        test_panphasia_and_validation_errors(music_bin, root)
        test_noncontiguous_mod_and_4level_zoom_vx(music_bin, root)
        print("ALL 7 GENETIC END-TO-END TESTS PASSED.")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
