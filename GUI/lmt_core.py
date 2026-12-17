"""
lmt_core.py - optics core of the Liquid Mirror Telescope Simulator (no GUI code in here).

Model (2D meridional slice through the rotation axis, all lengths in meters, vertex at the origin, y up):

  * A dish of liquid spinning at `rpm` has a paraboloidal free surface  y = a x^2,  a = w^2 / (2 g),
    w = 2 pi rpm / 60.  As a pure mirror this surface has focal length  f_ghost = 1 / (4a) = g / (2 w^2).
  * The oil surface reflects a small fraction of the light (silicone oil: 2.8 % = Fresnel reflectance of n = 1.40).
    This is the *ghost image*.
  * A reflective vinyl (mylar) sheet gives the *master image* (default 85 %). Two geometries:
      - "under_oil": the sheet lies under the oil, y = kappa * a x^2 - depth, with kappa = 0 (flat, plano-concave oil
        lens) .. 1 (same curvature as the oil). Light is refracted into the oil (Snell's law), reflected by the
        sheet and refracted back out. In the thin-oil limit the master focal length is
            f_master = f_ghost / (n kappa - (n - 1)).
        kappa = 0 gives a VIRTUAL focus of magnitude g / (2 (n-1) w^2); kappa = 4/7 (n = 1.40) gives a real focus
        at g / (2 (n-1) w^2); kappa = 1 gives the ghost focus.
      - "floating": the sheet floats on the oil and follows the surface (a pure mirror, no refraction).
  * Fresnel losses at the refractions are not modelled separately; the stated reflectivities are used as given.

Run `python lmt_core.py` for a quick self-test.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict, fields
from typing import Optional

import numpy as np

# --------------------------------------------------------------------------------------------------
# Liquids
# --------------------------------------------------------------------------------------------------

def _fresnel(n: float) -> float:
    """Normal-incidence reflectance of a free surface in air."""
    return ((n - 1.0) / (n + 1.0)) ** 2


# n = refractive index (sodium D line, about 20 C), density in kg/m^3, viscosity in cSt (mm^2/s) at about 20 C.
# Typical handbook / manufacturer values: real batches differ a little, and temperature moves the viscosity a lot.
LIQUIDS = {
    "siliconeOil5k": {"name": "Silicone oil (5k cSt)", "n": 1.40, "reflectivity": 0.028, "density": 970.0,
                      "viscosity_cst": 5000.0, "note": "stable, negligible evaporation"},
    "silicone100": {"name": "Silicone oil (100 cSt)", "n": 1.403, "density": 965.0, "viscosity_cst": 100.0,
                    "note": "stable; settles much faster than the thick oils"},
    "silicone10k": {"name": "Silicone oil (10k cSt)", "n": 1.403, "density": 970.0, "viscosity_cst": 10000.0,
                    "note": "stable; slow to settle"},
    "silicone50k": {"name": "Silicone oil (50k cSt)", "n": 1.403, "density": 970.0, "viscosity_cst": 50000.0,
                    "note": "stable; very slow to settle (hours for a thin film)"},
    "water": {"name": "Water", "n": 1.333, "density": 998.0, "viscosity_cst": 1.0,
              "note": "evaporates; high surface tension gives a meniscus at the rim"},
    "glycerin": {"name": "Glycerin", "n": 1.473, "density": 1261.0, "viscosity_cst": 1100.0,
                 "note": "hygroscopic: absorbs water from the air, so n and viscosity drift"},
    "cookingOil": {"name": "Cooking oil (vegetable)", "n": 1.47, "density": 918.0, "viscosity_cst": 65.0,
                   "note": "n depends on the oil; oxidises and yellows with time"},
}
for _v in LIQUIDS.values():
    _v.setdefault("reflectivity", _fresnel(_v["n"]))
DEFAULT_LIQUID = "siliconeOil5k"

TMIN = 1e-10  # minimum ray parameter for an intersection (meters)


# --------------------------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------------------------

@dataclass
class Params:
    # dish / liquid
    rpm: float = 30.0
    diameter: float = 1.0           # m
    gravity: float = 9.81           # m/s^2
    liquid: str = DEFAULT_LIQUID
    oil_depth: float = 0.003        # m, oil depth at the center above the vinyl
    # vinyl
    vinyl_mode: str = "under_oil"   # "under_oil" | "floating"
    vinyl_shape: str = "concave"    # "flat" | "concave"   (under_oil only)
    vinyl_curvature: float = 4 / 7  # kappa in 0..1       (under_oil + concave)
    vinyl_reflectivity: float = 0.85
    vinyl_behind_oil: bool = False  # vinyl only receives the light not reflected by the oil surface
    # light
    source: str = "collimated"      # "collimated" | "point"
    field_angle_deg: float = 0.0
    fill: float = 0.95              # beam covers this fraction of the dish diameter
    source_distance: float = 20.0   # m above the vertex, for source == "point"
    n_rays: int = 61

    # ---- derived quantities ----
    @property
    def liquid_data(self) -> dict:
        return LIQUIDS.get(self.liquid, LIQUIDS[DEFAULT_LIQUID])

    @property
    def n(self) -> float:
        return self.liquid_data["n"]

    @property
    def oil_reflectivity(self) -> float:
        return self.liquid_data["reflectivity"]

    @property
    def omega(self) -> float:
        return self.rpm * 2.0 * math.pi / 60.0

    @property
    def a(self) -> float:
        """Surface curvature coefficient, y = a x^2 (1/m)."""
        if self.gravity <= 0:
            return 0.0
        return self.omega ** 2 / (2.0 * self.gravity)

    @property
    def R(self) -> float:
        return self.diameter / 2.0

    @property
    def sag(self) -> float:
        return self.a * self.R ** 2

    @property
    def kappa(self) -> float:
        if self.vinyl_mode == "floating":
            return 1.0
        if self.vinyl_shape == "flat":
            return 0.0
        return min(1.0, max(0.0, self.vinyl_curvature))

    @property
    def f_ghost(self) -> float:
        a = self.a
        return math.inf if a <= 0 else 1.0 / (4.0 * a)

    def validate(self) -> "Params":
        self.diameter = max(1e-3, float(self.diameter))
        self.gravity = max(1e-3, float(self.gravity))
        self.rpm = max(0.0, float(self.rpm))
        self.oil_depth = max(1e-4, float(self.oil_depth))   # >= 0.1 mm keeps the two surfaces apart
        self.vinyl_curvature = min(1.0, max(0.0, float(self.vinyl_curvature)))
        self.vinyl_reflectivity = min(1.0, max(0.0, float(self.vinyl_reflectivity)))
        self.fill = min(1.0, max(0.05, float(self.fill)))
        self.n_rays = int(min(1001, max(5, int(self.n_rays))))
        if self.vinyl_mode not in ("under_oil", "floating"):
            self.vinyl_mode = "under_oil"
        if self.vinyl_shape not in ("flat", "concave"):
            self.vinyl_shape = "concave"
        if self.source not in ("collimated", "point"):
            self.source = "collimated"
        if self.liquid not in LIQUIDS:
            self.liquid = DEFAULT_LIQUID
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Params":
        known = {f.name for f in fields(Params)}
        return Params(**{k: v for k, v in d.items() if k in known}).validate()


# --------------------------------------------------------------------------------------------------
# Vector helpers
# --------------------------------------------------------------------------------------------------

def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def normal_up(a: float, x):
    """Unit normal of the surface y = a x^2 pointing up (out of the bowl), shape (N,2)."""
    x = np.asarray(x, dtype=float)
    nx = -2.0 * a * x
    nl = np.sqrt(nx * nx + 1.0)
    return np.stack([nx / nl, 1.0 / nl], axis=-1)


def reflect(v, n):
    d = (v * n).sum(-1, keepdims=True)
    return v - 2.0 * d * n


def refract(v, N, eta):
    """Vector form of Snell's law. N is the unit normal opposing v. Returns (direction, ok) - ok False for TIR."""
    cosi = -(v * N).sum(-1)
    k = 1.0 - eta * eta * (1.0 - cosi * cosi)
    ok = k >= 0
    c = eta * cosi - np.sqrt(np.where(ok, k, 0.0))
    return eta * v + c[:, None] * N, ok


def intersect(px, py, vx, vy, a, c, R, tmin=TMIN):
    """
    Vectorised: smallest t > tmin where (px,py)+t(vx,vy) meets y = a x^2 + c with |x| <= R. NaN where none.
    """
    px, py, vx, vy = np.broadcast_arrays(*[np.asarray(q, dtype=float) for q in (px, py, vx, vy)])
    A = a * vx * vx
    B = 2.0 * a * px * vx - vy
    C = a * px * px + c - py
    with np.errstate(all="ignore"):
        disc = B * B - 4.0 * A * C
        sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
        sgn = np.where(B >= 0, 1.0, -1.0)
        q = -0.5 * (B + sgn * sq)
        r1 = q / A
        r2 = C / q
        cands = np.stack([r1, r2])
        xs = px[None] + cands * vx[None]
        valid = np.isfinite(cands) & (cands > tmin) & (np.abs(xs) <= R * (1.0 + 1e-9))
        best = np.where(valid, cands, np.inf).min(axis=0)
    return np.where(np.isfinite(best), best, np.nan)


# --------------------------------------------------------------------------------------------------
# Ray tracing
# --------------------------------------------------------------------------------------------------

@dataclass
class TraceResult:
    O: np.ndarray            # (N,2) ray origins
    D: np.ndarray            # (N,2) unit directions
    H: np.ndarray            # (N,2) hit on the oil surface (nan if the ray misses the dish)
    hit: np.ndarray          # (N,) bool
    G: np.ndarray            # (N,2) ghost direction
    ghost_b: np.ndarray      # (N,) ghost brightness (relative to incident = 1)
    V: np.ndarray            # (N,2) point on the vinyl
    E: np.ndarray            # (N,2) point where the master ray leaves the oil surface
    M: np.ndarray            # (N,2) master direction after leaving
    master_ok: np.ndarray    # (N,) bool
    master_b: np.ndarray     # (N,) master brightness
    x_ref: Optional[np.ndarray] = None  # (N,) position in the entrance aperture (for area weighting)


def trace_rays(p: Params, O, D) -> TraceResult:
    O = np.atleast_2d(np.asarray(O, dtype=float))
    D = _unit(np.atleast_2d(np.asarray(D, dtype=float)))
    if D.shape[0] != O.shape[0]:
        D = np.broadcast_to(D, O.shape).copy()
    N = O.shape[0]
    a, R, n, t0 = p.a, p.R, p.n, p.oil_depth

    t = intersect(O[:, 0], O[:, 1], D[:, 0], D[:, 1], a, 0.0, R)
    hit = np.isfinite(t)
    H = O + D * np.where(hit, t, np.nan)[:, None]
    xh = np.where(hit, H[:, 0], 0.0)

    nu = normal_up(a, xh)
    dd = (D * nu).sum(-1)
    G = reflect(D, nu)
    ghost_b = np.where(hit, p.oil_reflectivity, 0.0)
    from_above = hit & (dd < 0)

    Rv = p.vinyl_reflectivity * ((1.0 - p.oil_reflectivity) if p.vinyl_behind_oil else 1.0)

    V = np.full((N, 2), np.nan)
    E = np.full((N, 2), np.nan)
    M = np.full((N, 2), np.nan)
    ok = from_above.copy()

    Hs = np.where(hit[:, None], H, 0.0)
    if p.vinyl_mode == "floating":
        sv = intersect(Hs[:, 0], Hs[:, 1], D[:, 0], D[:, 1], a, -t0, R)
        ok &= np.isfinite(sv)
        Vv = Hs + D * np.where(ok, sv, 0.0)[:, None]
        r = reflect(D, normal_up(a, Vv[:, 0]))
        se = intersect(Vv[:, 0], Vv[:, 1], r[:, 0], r[:, 1], a, 0.0, R)
        ok &= np.isfinite(se)
        Ev = Vv + r * np.where(ok, se, 0.0)[:, None]
        Mv = r
    else:
        av = p.kappa * a
        T, ok1 = refract(D, nu, 1.0 / n)
        ok &= ok1
        sv = intersect(Hs[:, 0], Hs[:, 1], T[:, 0], T[:, 1], av, -t0, R)
        ok &= np.isfinite(sv)
        Vv = Hs + T * np.where(ok, sv, 0.0)[:, None]
        r = reflect(T, normal_up(av, Vv[:, 0]))
        se = intersect(Vv[:, 0], Vv[:, 1], r[:, 0], r[:, 1], a, 0.0, R)
        ok &= np.isfinite(se)
        Ev = Vv + r * np.where(ok, se, 0.0)[:, None]
        nuE = normal_up(a, Ev[:, 0])
        Mv, ok3 = refract(r, -nuE, n)
        ok &= ok3

    V[ok] = Vv[ok]
    E[ok] = Ev[ok]
    M[ok] = Mv[ok]
    master_b = np.where(ok, Rv, 0.0)
    return TraceResult(O, D, H, hit, G, ghost_b, V, E, M, ok, master_b)


def rim_y(p: Params) -> float:
    return p.sag


def source_height(p: Params) -> float:
    """Height from which the incident rays are drawn in the diagram."""
    return rim_y(p) + 0.35 * p.diameter


def make_rays(p: Params, n: Optional[int] = None):
    """Rays for the diagram (or for an analysis when n is given). Returns (O, D, x_ref)."""
    n = int(n or p.n_rays)
    R = p.R
    xr = np.linspace(-p.fill * R, p.fill * R, n)
    y_ref = rim_y(p)
    th = math.radians(p.field_angle_deg)
    if p.source == "collimated":
        d = np.array([math.sin(th), -math.cos(th)])
        y0 = source_height(p)
        s = (y0 - y_ref) / math.cos(th)
        P = np.stack([xr, np.full(n, y_ref)], axis=-1)
        O = P - s * d[None, :]
        D = np.broadcast_to(d, O.shape).copy()
    else:
        ysrc = max(p.source_distance, y_ref + 0.05 * p.diameter)
        src = np.array([ysrc * math.tan(th), ysrc])
        P = np.stack([xr, np.full(n, y_ref)], axis=-1)
        O = np.broadcast_to(src, P.shape).copy()
        D = _unit(P - O)
    return O, D, xr


def axis_crossing(E, M):
    """Where the (extended) outgoing rays cross the optical axis x = 0: returns (y, s) with s the ray parameter."""
    with np.errstate(all="ignore"):
        s = -E[:, 0] / M[:, 0]
        y = E[:, 1] + s * M[:, 1]
    ok = np.isfinite(y) & (np.abs(M[:, 0]) > 1e-12)
    return np.where(ok, y, np.nan), np.where(ok, s, np.nan)


# --------------------------------------------------------------------------------------------------
# Focal lengths
# --------------------------------------------------------------------------------------------------

def master_focus(p: Params) -> Optional[float]:
    """Paraxial master focus (m) measured along the axis from the vertex: > 0 real (above), < 0 virtual (below).
    None when there is none (flat surface or parallel exit rays)."""
    if p.a <= 0:
        return None
    x = 0.02 * p.R
    top = rim_y(p) + p.diameter
    res = trace_rays(p, [[x, top]], [[0.0, -1.0]])
    if not res.master_ok[0]:
        return None
    y, _ = axis_crossing(res.E, res.M)
    if not np.isfinite(y[0]) or abs(y[0]) > 1e7 * p.diameter:
        return None
    return float(y[0])


def master_power(p: Params) -> float:
    """1 / f_master (1/m); 0 for parallel rays or a flat dish. Smooth through infinity."""
    f = master_focus(p)
    return 0.0 if f is None else 1.0 / f


def thin_lens_master_focus(p: Params) -> Optional[float]:
    """Thin-oil formula f_master = f_ghost / (n kappa - (n-1)) (under_oil). None if infinite."""
    if math.isinf(p.f_ghost):
        return None
    if p.vinyl_mode == "floating":
        return p.f_ghost
    den = p.n * p.kappa - (p.n - 1.0)
    return None if abs(den) < 1e-9 else p.f_ghost / den


def solve_kappa(p: Params, ratio: float) -> tuple[float, bool]:
    """
    Find the vinyl curvature kappa so that the paraxial master focus is a REAL focus at `ratio` x f_ghost.
    Returns (kappa, reachable). If the target lies outside what kappa in [0,1] can give, the nearest end is returned.
    """
    q = Params.from_dict(p.to_dict())
    q.vinyl_mode, q.vinyl_shape = "under_oil", "concave"
    if q.a <= 0:
        return q.vinyl_curvature, False
    target = 1.0 / (ratio * q.f_ghost)

    def power(k):
        q.vinyl_curvature = k
        return master_power(q)

    lo, hi = 0.0, 1.0
    plo, phi = power(lo), power(hi)
    if target <= plo:
        return lo, abs(target - plo) < 1e-9
    if target >= phi:
        return hi, abs(target - phi) < 1e-9
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if power(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), True


# --------------------------------------------------------------------------------------------------
# Image quality (on-axis): radial energy distribution, RMS radius, encircled energy
# --------------------------------------------------------------------------------------------------

@dataclass
class ImageStats:
    name: str
    plane_y: float            # best-focus plane (m above the vertex); < 0 means a virtual image
    virtual: bool
    rms: float                # RMS radius at the best plane (m)
    r50: float
    r80: float
    r_ee: np.ndarray          # sorted radii (m)
    ee: np.ndarray            # encircled energy fraction at those radii (0..1)
    throughput: float         # fraction of the incident light that ends up in this image
    focal: float              # paraxial focal length used for the angular blur (m, signed)
    rms_arcsec: Optional[float]
    r80_arcsec: Optional[float]


def _stats_from_rays(name, E, M, w, valid, focal, throughput_weight, collimated) -> Optional[ImageStats]:
    valid = valid & np.isfinite(E[:, 0]) & (np.abs(M[:, 1]) > 1e-9)
    if valid.sum() < 3 or w[valid].sum() <= 0:
        return None
    E, M, w = E[valid], M[valid], w[valid]
    m = M[:, 0] / M[:, 1]
    A = E[:, 0] - m * E[:, 1]
    sw = w.sum()
    den = (w * m * m).sum()
    y_best = -(w * A * m).sum() / den if den > 1e-30 else float(np.average(E[:, 1], weights=w))
    r = np.abs(A + m * y_best)
    rms = math.sqrt(float((w * r * r).sum() / sw))
    order = np.argsort(r)
    rs, ws = r[order], w[order]
    ee = np.cumsum(ws) / sw
    r50 = float(np.interp(0.5, ee, rs))
    r80 = float(np.interp(0.8, ee, rs))
    # virtual if the plane lies behind the points where the rays leave the surface (rays have to be extended backwards)
    s_med = float(np.median((y_best - E[:, 1]) / M[:, 1]))
    virtual = s_med < 0
    arc = (lambda v: v / abs(focal) * 206264.806) if (collimated and focal and np.isfinite(focal)) else (lambda v: None)
    return ImageStats(name, float(y_best), virtual, rms, r50, r80, rs, ee, throughput_weight, focal,
                      arc(rms), arc(r80))


def _analysis_setup(p: Params, n: int):
    """On-axis rays for the image analysis: returns (trace result, annulus weights, collimated flag)."""
    R = p.R
    xr = (np.arange(n) + 0.5) / n * p.fill * R         # positive half, midpoint samples
    y_ref = rim_y(p)
    collimated = p.source == "collimated"
    if collimated:
        O = np.stack([xr, np.full(n, y_ref + p.diameter)], axis=-1)
        D = np.tile([0.0, -1.0], (n, 1))
    else:
        ysrc = max(p.source_distance, y_ref + 0.05 * p.diameter)
        O = np.tile([0.0, ysrc], (n, 1))
        D = _unit(np.stack([xr, np.full(n, y_ref)], axis=-1) - O)
    res = trace_rays(p, O, D)
    return res, np.abs(xr), collimated        # |x| = annulus area weight (rotational symmetry)


def analyze(p: Params, n: int = 1201) -> Optional[dict]:
    """On-axis analysis of the ghost and master images (returns None for a tilted beam / flat dish)."""
    if abs(p.field_angle_deg) > 1e-9 or p.a <= 0:
        return None
    res, w, collimated = _analysis_setup(p, n)
    wsum = w.sum()
    ghost = _stats_from_rays("Ghost (oil surface)", res.H, res.G, w * res.ghost_b, res.hit, p.f_ghost,
                             float((w * res.ghost_b).sum() / wsum), collimated)
    mf = master_focus(p)
    master = _stats_from_rays("Master (vinyl)", res.E, res.M, w * res.master_b, res.master_ok,
                              mf if mf is not None else math.inf,
                              float((w * res.master_b).sum() / wsum), collimated)
    return {"ghost": ghost, "master": master, "n": n}


@dataclass
class GhostAtMaster:
    """The ghost as a camera placed at the master image's best-focus plane sees it (on-axis)."""
    plane_y: float            # master best-focus plane (m above the vertex)
    defocus: float            # plane_y - ghost best-focus plane (m)
    rms: float                # RMS radius of the defocused ghost at that plane (m)
    r80: float                # 80 % encircled-energy radius of the ghost at that plane (m)
    r80_arcsec: Optional[float]
    energy_ratio_pct: float   # ghost light / master light, in percent


def ghost_at_master_plane(p: Params, n: int = 1201) -> Optional[GhostAtMaster]:
    """
    Where does the ghost land on a detector placed at the master image's best-focus plane?
    None unless the master forms a REAL on-axis image (collimated or point source, field angle 0).
    """
    if abs(p.field_angle_deg) > 1e-9 or p.a <= 0:
        return None
    res, w, collimated = _analysis_setup(p, n)
    ms = _stats_from_rays("Master", res.E, res.M, w * res.master_b, res.master_ok,
                          1.0, 0.0, False)
    gs = _stats_from_rays("Ghost", res.H, res.G, w * res.ghost_b, res.hit, 1.0, 0.0, False)
    if ms is None or gs is None or ms.virtual:
        return None
    valid = res.hit & (np.abs(res.G[:, 1]) > 1e-9)
    E, M, wg = res.H[valid], res.G[valid], (w * res.ghost_b)[valid]
    m = M[:, 0] / M[:, 1]
    r = np.abs(E[:, 0] - m * E[:, 1] + m * ms.plane_y)
    order = np.argsort(r)
    rs, ee = r[order], np.cumsum(wg[order]) / wg.sum()
    rms = math.sqrt(float((wg * r * r).sum() / wg.sum()))
    r80 = float(np.interp(0.8, ee, rs))
    mf = master_focus(p)
    arc = (r80 / abs(mf) * 206264.806) if (collimated and mf) else None
    ratio = 100.0 * float((w * res.ghost_b)[res.hit].sum() / max((w * res.master_b)[res.master_ok].sum(), 1e-30))
    return GhostAtMaster(ms.plane_y, ms.plane_y - gs.plane_y, rms, r80, arc, ratio)


# --------------------------------------------------------------------------------------------------
# Summary and design table
# --------------------------------------------------------------------------------------------------

def mean_oil_thickness(p: Params) -> float:
    """Mean oil thickness over the dish (m): the centre depth plus the bowl contribution."""
    if p.vinyl_mode == "floating":
        return p.oil_depth
    return p.oil_depth + (1.0 - p.kappa) * p.sag / 2.0


def settle_time_scale(p: Params) -> dict:
    """
    Order-of-magnitude time for the liquid to settle into the paraboloid.
      lubrication  3 nu R^2 / (g h^3)   thin-film redistribution (viscous liquids are slow)
      ekman        h / sqrt(nu Omega)   spin-up by Ekman pumping (thin low-viscosity liquids are slow)
    The slower of the two is reported. This is a scaling estimate, not a prediction: real settling to optical
    quality takes a few times longer, and temperature changes the viscosity strongly.
    """
    nu = p.liquid_data["viscosity_cst"] * 1e-6
    h = max(mean_oil_thickness(p), 1e-4)
    lub = 3.0 * nu * p.R ** 2 / (p.gravity * h ** 3)
    om = p.omega
    ekman = h / math.sqrt(nu * om) if om > 0 else 0.0
    return {"lubrication": lub, "ekman": ekman, "total": max(lub, ekman), "h": h}


def fmt_duration(sec: float) -> str:
    if not math.isfinite(sec):
        return "inf"
    if sec < 1:
        return f"{sec * 1e3:.0f} ms"
    if sec < 120:
        return f"{sec:.0f} s"
    if sec < 7200:
        return f"{sec / 60:.0f} min"
    return f"{sec / 3600:.1f} h"


def summary(p: Params) -> dict:
    fg = p.f_ghost
    mf = master_focus(p)
    thin = thin_lens_master_focus(p)
    if p.a <= 0:
        kind = "none"
    elif mf is None:
        kind = "infinite"
    else:
        kind = "real" if mf > 0 else "virtual"
    return {
        "omega": p.omega, "a": p.a, "sag": p.sag, "rim_oil_depth": p.sag + p.oil_depth,
        "f_ghost": fg, "fnum_ghost": fg / p.diameter if math.isfinite(fg) else math.inf,
        "f_master": mf, "f_master_thin": thin, "master_kind": kind,
        "fnum_master": (abs(mf) / p.diameter) if mf is not None else math.inf,
        "ghost_pct": 100 * p.oil_reflectivity, "master_pct": 100 * p.vinyl_reflectivity
        * ((1 - p.oil_reflectivity) if p.vinyl_behind_oil else 1.0),
        "kappa": p.kappa, "n": p.n, "liquid": p.liquid_data["name"],
        "viscosity_cst": p.liquid_data["viscosity_cst"], "settle": settle_time_scale(p)["total"],
    }


def _fmt_m(v) -> str:
    """ASCII length formatting (meters -> um / mm / m)."""
    if v is None or not math.isfinite(v):
        return "inf"
    a = abs(v)
    if a < 1e-3:
        return f"{v * 1e6:.1f} um"
    if a < 1:
        return f"{v * 1e3:.2f} mm"
    return f"{v:.3f} m"


def report_text(p: Params) -> str:
    """Plain-text (ASCII) report used by the command line interface."""
    p.validate()
    s = summary(p)
    vin = ("floating on the oil (pure mirror)" if p.vinyl_mode == "floating" else
           ("flat sheet under the oil" if p.vinyl_shape == "flat" else
            f"concave sheet under the oil, curvature kappa = {p.kappa:.3f}"))
    mf = s["f_master"]
    if s["master_kind"] == "none":
        mtxt = "no focus (dish not rotating)"
    elif mf is None:
        mtxt = "parallel exit rays (focus at infinity)"
    else:
        mtxt = f"{_fmt_m(mf)} ({'real, above the dish' if mf > 0 else 'VIRTUAL, below the dish'})"
    L = [
        "Liquid mirror simulation",
        f"  dish {p.diameter:.3f} m at {p.rpm:.2f} RPM  (omega = {s['omega']:.3f} rad/s, g = {p.gravity:.2f} m/s^2)",
        f"  bowl depth {s['sag'] * 1e3:.2f} mm, oil depth at center {p.oil_depth * 1e3:.2f} mm",
        f"  liquid {p.liquid_data['name']} (n = {p.n:.3f}, surface reflectance {p.oil_reflectivity * 100:.2f} %, "
        f"{p.liquid_data['viscosity_cst']:g} cSt); vinyl: {vin}",
        f"  settling time scale about {fmt_duration(settle_time_scale(p)['total'])} (order of magnitude)",
        f"Ghost focus  : {_fmt_m(s['f_ghost'])} (f/{s['fnum_ghost']:.2f}), {s['ghost_pct']:.1f} % of the light",
        f"Master focus : {mtxt}, {s['master_pct']:.1f} % of the light",
    ]
    if s["f_master_thin"] is not None:
        L.append(f"  thin-oil formula for the master focus: {_fmt_m(s['f_master_thin'])}")
    a = analyze(p)
    if a:
        for key in ("ghost", "master"):
            st = a[key]
            if st is None:
                continue
            arc = f", angular r80 {st.r80_arcsec:.1f} arcsec" if st.r80_arcsec is not None else ""
            L.append(f"{st.name}: {'virtual' if st.virtual else 'real'} image plane y = {st.plane_y:.4f} m, "
                     f"RMS {_fmt_m(st.rms)}, r80 {_fmt_m(st.r80)}{arc}")
        gm = ghost_at_master_plane(p)
        if gm:
            L.append(f"Ghost seen at the master plane: defocused to r80 = {_fmt_m(gm.r80)}"
                     + (f" ({gm.r80_arcsec:.1f} arcsec)" if gm.r80_arcsec is not None else "")
                     + f", carrying {gm.energy_ratio_pct:.2f} % of the master's light (defocus {_fmt_m(gm.defocus)})")
    else:
        L.append("(image-quality analysis needs a rotating dish and field angle 0)")
    return "\n".join(L)


def design_table(p: Params, rpms) -> list[dict]:
    rows = []
    for rpm in rpms:
        q = Params.from_dict(p.to_dict())
        q.rpm = float(rpm)
        s = summary(q)
        rows.append({"rpm": float(rpm), **s})
    return rows


def rpm_for_focal_length(f: float, g: float = 9.81) -> float:
    """RPM of a pure mirror (the ghost) with focal length f: w = sqrt(g / (2 f))."""
    return 60.0 / (2.0 * math.pi) * math.sqrt(g / (2.0 * f))


# --------------------------------------------------------------------------------------------------
# Diagram geometry (consumed by the GUI canvas)
# --------------------------------------------------------------------------------------------------

@dataclass
class Diagram:
    oil_surface: np.ndarray
    vinyl: np.ndarray
    walls: list
    oil_fill: np.ndarray
    # ray segments, each (K,2,2) arrays of [start,end]; with alpha arrays (K,)
    incident: np.ndarray
    ghost: np.ndarray
    ghost_alpha: np.ndarray
    master_in: np.ndarray       # inside the oil: H -> V -> E (as two segments per ray, stored (K,3,2) polylines)
    master_out: np.ndarray
    master_alpha: np.ndarray
    master_virtual: np.ndarray  # dashed back-extensions
    ghost_focus: Optional[tuple]
    master_focus: Optional[tuple]
    y_source: float
    y_cap: float
    bbox: tuple                 # (xmin, xmax, ymin, ymax)
    lost: int
    n_rays: int


def _curve(a, c, R, n=161):
    x = np.linspace(-R, R, n)
    return np.stack([x, a * x * x + c], axis=-1)


def build_diagram(p: Params) -> Diagram:
    p.validate()
    D_, R = p.diameter, p.R
    a, t0, kap = p.a, p.oil_depth, p.kappa
    oil = _curve(a, 0.0, R)
    vin = _curve(kap * a, -t0, R)
    walls = [np.array([[x, a * x * x], [x, kap * a * x * x - t0]]) for x in (-R, R)]
    fill = np.vstack([oil, vin[::-1]])

    O, D, xr = make_rays(p)
    res = trace_rays(p, O, D)
    mf = master_focus(p)
    fg = p.f_ghost
    base = source_height(p)

    y_cap = base
    reals = [f for f in (fg if math.isfinite(fg) else None, mf if (mf is not None and mf > 0) else None)
             if f is not None]
    if reals:
        y_cap = max(base, min(1.25 * max(reals), rim_y(p) + 6.0 * D_))

    # incident rays, drawn from the source height down to the surface
    inc, ghost, galpha, min_, mout, malpha, mvirt = [], [], [], [], [], [], []
    lost = 0
    with np.errstate(all="ignore"):
        for i in range(len(O)):
            tb = (base - O[i, 1]) / D[i, 1] if abs(D[i, 1]) > 1e-12 else 0.0
            start = O[i] + D[i] * max(tb, 0.0)
            if not res.hit[i]:
                inc.append([start, start + D[i] * 2.0 * D_])
                continue
            inc.append([start, res.H[i]])
            # ghost
            g = res.G[i]
            tg = (y_cap - res.H[i, 1]) / g[1] if g[1] > 1e-9 else np.inf
            Lg = 2.0 * D_ if (not np.isfinite(tg) or tg <= 0) else min(tg, 8.0 * D_)
            ghost.append([res.H[i], res.H[i] + g * Lg])
            galpha.append(res.ghost_b[i])
            # master
            if res.master_ok[i]:
                min_.append([res.H[i], res.V[i], res.E[i]])
                m = res.M[i]
                tm = (y_cap - res.E[i, 1]) / m[1] if m[1] > 1e-9 else np.inf
                Lm = 2.0 * D_ if (not np.isfinite(tm) or tm <= 0) else min(tm, 8.0 * D_)
                mout.append([res.E[i], res.E[i] + m * Lm])
                malpha.append(res.master_b[i])
                if mf is not None and mf < 0 and i % 3 == 0:
                    yc, s = axis_crossing(res.E[i:i + 1], res.M[i:i + 1])
                    if np.isfinite(yc[0]) and s[0] < 0 and abs(s[0]) < 8 * D_:
                        mvirt.append([res.E[i], [0.0, yc[0]]])
            else:
                lost += 1

    arr = lambda x, shape: np.array(x, dtype=float).reshape((-1,) + shape) if len(x) else np.zeros((0,) + shape)
    bb_x = max(R * 1.4, 0.2)
    ymin = -max(0.25 * D_, t0 * 3)
    if mf is not None and mf < 0 and abs(mf) <= 6.0 * D_:
        ymin = min(ymin, mf - 0.15 * D_)       # keep a nearby virtual focus in view
    bbox = (-bb_x, bb_x, ymin, y_cap + 0.08 * D_)
    gf = (0.0, fg) if math.isfinite(fg) else None
    mfp = (0.0, mf) if mf is not None else None
    return Diagram(oil, vin, walls, fill, arr(inc, (2, 2)), arr(ghost, (2, 2)), np.array(galpha, dtype=float),
                   arr(min_, (3, 2)), arr(mout, (2, 2)), np.array(malpha, dtype=float), arr(mvirt, (2, 2)),
                   gf, mfp, base, y_cap, bbox, lost, len(O))


# --------------------------------------------------------------------------------------------------
# Export to the Ray Optics web simulator (needs the LiquidMirror patch)
# --------------------------------------------------------------------------------------------------

def export_rayoptics_scene(p: Params, name: str = "Liquid mirror telescope") -> dict:
    p.validate()
    px = 400.0                                       # scene units for the dish diameter
    cx, ybase = 500.0, 560.0
    hw = p.fill * px / 2.0
    obj = {
        "type": "LiquidMirror",
        "p1": {"x": cx - px / 2, "y": ybase}, "p2": {"x": cx + px / 2, "y": ybase},
        "rpm": p.rpm, "diameter": p.diameter, "gravity": p.gravity, "liquid": p.liquid,
        "vinylMode": "underOil" if p.vinyl_mode == "under_oil" else "floating",
        "vinylShape": p.vinyl_shape, "vinylCurvature": p.vinyl_curvature,
        "filmDepth": p.oil_depth, "vinylReflectivity": p.vinyl_reflectivity,
        "vinylBehindOil": bool(p.vinyl_behind_oil),
    }
    beam = {"type": "Beam", "p1": {"x": cx + hw, "y": 40.0}, "p2": {"x": cx - hw, "y": 40.0}, "brightness": 0.5}
    return {"version": 5, "name": name, "objs": [beam, obj], "width": 1000, "height": 700,
            "rayModeDensity": 0.3, "lengthScale": 1, "origin": {"x": 0, "y": 0}, "scale": 1}


def save_json(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# --------------------------------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------------------------------

def selftest(verbose: bool = True) -> bool:
    fails = []

    def ok(cond, msg):
        if verbose:
            print(("PASS  " if cond else "FAIL  ") + msg)
        if not cond:
            fails.append(msg)

    g, n = 9.81, 1.40
    p = Params(rpm=20, diameter=1.0, oil_depth=0.0005, vinyl_shape="flat")
    w = 20 * 2 * math.pi / 60
    fg = g / (2 * w * w)
    ok(abs(p.f_ghost - fg) < 1e-12, f"ghost focal length g/(2w^2) = {fg:.4f} m")
    mf = master_focus(p)
    ok(mf is not None and mf < 0 and abs(abs(mf) - fg / (n - 1)) / (fg / (n - 1)) < 0.01,
       f"flat vinyl: VIRTUAL master focus {mf:.3f} m = -g/(2(n-1)w^2)")
    q = Params(rpm=20, diameter=1.0, oil_depth=0.0005, vinyl_curvature=4 / 7)
    mf2 = master_focus(q)
    ok(mf2 is not None and abs(mf2 - fg / (n - 1)) / (fg / (n - 1)) < 0.03,
       f"kappa=4/7: REAL master focus {mf2:.3f} m = g/(2(n-1)w^2)")
    k, reach = solve_kappa(q, 2.5)
    ok(reach and abs(k - 4 / 7) < 0.02, f"solve_kappa(2.5) = {k:.4f}")
    s = analyze(Params(rpm=20, vinyl_curvature=4 / 7))
    ok(s is not None and s["ghost"].rms < 1e-6, "on-axis parabolic ghost image is a point (RMS ~ 0)")
    ok(s["master"].rms > s["ghost"].rms, "master image has some aberration (RMS > ghost)")
    t = trace_rays(Params(rpm=20), [[0.1, 2.0]], [[0.0, -1.0]])
    ok(abs(t.ghost_b[0] - 0.028) < 1e-12 and abs(t.master_b[0] - 0.85) < 1e-12, "ghost 2.8 %, master 85 %")
    print("\nALL PASSED" if not fails else f"\n{len(fails)} FAILED")
    return not fails


if __name__ == "__main__":
    raise SystemExit(0 if selftest() else 1)
