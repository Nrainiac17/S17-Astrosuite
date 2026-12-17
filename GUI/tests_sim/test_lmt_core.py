"""Tests for lmt_core (plain asserts; run `python test_lmt_core.py` or `pytest`)."""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import lmt_core as C
from lmt_core import Params

g, n = 9.81, 1.40
FAILS = []
def ok(c, m):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: FAILS.append(m)

def test_all():
    # --- formulas ---
    p = Params(rpm=60, diameter=1.0); w = 2*math.pi
    ok(abs(p.f_ghost - g/(2*w*w)) < 1e-12, "f_ghost = g/(2 w^2)")
    ok(abs(Params(rpm=40).f_ghost*4 - Params(rpm=20).f_ghost) < 1e-12, "doubling RPM quarters f_ghost")
    ok(abs(Params(rpm=60).sag - 0.25/(4*Params(rpm=60).f_ghost)) < 1e-12, "sag = R^2/(4f)")
    ok(abs(C.rpm_for_focal_length(Params(rpm=37.5).f_ghost) - 37.5) < 1e-9, "rpm_for_focal_length inverts f_ghost")

    # --- thin-lens table vs. exact trace (same numbers as the browser version) ---
    fG = Params(rpm=20).f_ghost
    for kappa in [0, 0.2, 0.4, 4/7, 0.8, 1.0]:
        q = Params(rpm=20, oil_depth=0.0005, vinyl_curvature=kappa)
        f = C.master_focus(q); den = n*kappa-(n-1); pred = fG/den
        if abs(den) > 0.05:
            ok(abs(f-pred)/abs(pred) < 0.03, f"kappa={kappa:.3f}: traced {f:.3f} m vs thin-lens {pred:.3f} m")
    ok(C.master_focus(Params(rpm=20, oil_depth=0.0005, vinyl_shape="flat")) < 0, "flat vinyl -> virtual focus")
    ok(C.master_focus(Params(rpm=20, oil_depth=0.0005, vinyl_curvature=1.0)) > 0, "kappa=1 -> real focus")
    fpar = C.master_focus(Params(rpm=20, oil_depth=0.0005, vinyl_curvature=(n-1)/n))
    ok(fpar is None or abs(fpar) > 50*fG, "kappa=(n-1)/n -> parallel exit rays")
    for rpm in [10, 20, 45, 90]:
        q = Params(rpm=rpm, oil_depth=0.0005, vinyl_curvature=4/7)
        ok(abs(C.master_focus(q)/q.f_ghost - 2.5) < 0.1, f"kappa=4/7 at {rpm} RPM: ratio {C.master_focus(q)/q.f_ghost:.3f}")
    fl = Params(rpm=20, vinyl_mode="floating", oil_depth=0.0005)
    ok(abs(C.master_focus(fl) - fG) < 0.01, "floating vinyl behaves as a pure mirror (focus = ghost focus)")
    for ratio in [1.5, 2.5, 4.0]:
        k, reach = C.solve_kappa(Params(rpm=25, oil_depth=0.001), ratio)
        q = Params(rpm=25, oil_depth=0.001, vinyl_curvature=k)
        ok(reach and abs(C.master_focus(q)/q.f_ghost - ratio) < 0.02, f"solve_kappa({ratio}) -> kappa={k:.4f}, ratio={C.master_focus(q)/q.f_ghost:.3f}")
    k, reach = C.solve_kappa(Params(rpm=25), 0.5)
    ok(not reach and k == 1.0, "solve_kappa flags an unreachable target (ratio < 1) and clamps to kappa=1")

    # --- brightness ---
    t = C.trace_rays(Params(rpm=20), [[0.1, 2.0]], [[0.0, -1.0]])
    ok(abs(t.ghost_b[0]-0.028) < 1e-12 and abs(t.master_b[0]-0.85) < 1e-12, "ghost 2.8 % / master 85 %")
    t = C.trace_rays(Params(rpm=20, vinyl_behind_oil=True), [[0.1, 2.0]], [[0.0, -1.0]])
    ok(abs(t.master_b[0]-0.85*(1-0.028)) < 1e-12, "vinyl_behind_oil: master = 0.85*(1-0.028)")

    # --- geometry / losses ---
    t = C.trace_rays(Params(rpm=20), [[0.7, 2.0]], [[0.0, -1.0]])
    ok(not t.hit[0] and not t.master_ok[0], "ray outside the rim misses")
    t = C.trace_rays(Params(rpm=0), [[0.2, 2.0]], [[0.0, -1.0]])
    ok(t.hit[0] and abs(t.G[0,0]) < 1e-12 and t.G[0,1] > 0 and t.master_ok[0] and abs(t.M[0,0]) < 1e-12 and t.M[0,1] > 0,
       "0 RPM: flat dish returns rays straight back (slab)")
    ok(C.master_focus(Params(rpm=0)) is None and C.analyze(Params(rpm=0)) is None, "0 RPM: no focus / no analysis")
    # Snell slab sanity: oblique ray through a flat oil layer exits parallel to itself
    th = 0.5; v = np.array([[math.sin(th), -math.cos(th)]])
    t = C.trace_rays(Params(rpm=0), [[0.0, 0.0] - v[0]*1.0 + [0, 0]], v)
    ang = math.atan2(t.M[0,0], t.M[0,1])
    ok(abs(ang - th) < 1e-9, f"slab: exit angle = entry angle ({ang:.6f} rad)")
    # TIR / wall loss: a very steep bowl loses rays but never produces NaN brightness
    t = C.trace_rays(Params(rpm=110, oil_depth=0.01), *C.make_rays(Params(rpm=110))[:2])
    ok(np.all(np.isfinite(t.master_b)), "steep bowl: finite brightness everywhere")

    # --- image analysis ---
    p = Params(rpm=20, oil_depth=0.003, vinyl_curvature=4/7)
    s = C.analyze(p)
    gh, ms = s["ghost"], s["master"]
    ok(gh.rms < 1e-9 and abs(gh.plane_y - p.f_ghost) < 1e-6, f"ghost: point image at f_ghost (rms={gh.rms:.2e} m, plane={gh.plane_y:.4f} m)")
    ok(ms.rms > 1e-5 and not ms.virtual, f"master: aberrated REAL image rms={ms.rms*1e3:.3f} mm, r80={ms.r80*1e3:.3f} mm at y={ms.plane_y:.3f} m")
    ok(abs(gh.throughput-0.028) < 1e-9 and abs(ms.throughput-0.85) < 0.2, f"throughput ghost={gh.throughput:.4f}, master={ms.throughput:.3f}")
    ok(np.all(np.diff(ms.ee) >= -1e-12) and abs(ms.ee[-1]-1) < 1e-9, "encircled energy is monotonic and ends at 1")
    # closed-form best plane vs brute-force scan
    O = np.stack([(np.arange(1201)+0.5)/1201*0.95*0.5, np.full(1201, 3.0)], axis=-1)
    res = C.trace_rays(p, O, np.tile([0.0,-1.0],(1201,1)))
    w = np.abs(O[:,0])*res.master_b; v = res.master_ok
    def rms_at(y):
        m = res.M[v,0]/res.M[v,1]; A = res.E[v,0]-m*res.E[v,1]; r = A+m*y
        return math.sqrt((w[v]*r*r).sum()/w[v].sum())
    ys = np.linspace(ms.plane_y-0.05, ms.plane_y+0.05, 2001)
    yb = ys[np.argmin([rms_at(y) for y in ys])]
    ok(abs(yb-ms.plane_y) < 1e-4 and abs(rms_at(ms.plane_y)-ms.rms) < 1e-12, "closed-form best-focus plane matches brute-force scan")
    fv = C.analyze(Params(rpm=20, oil_depth=0.0005, vinyl_shape="flat"))["master"]
    ok(fv.virtual and fv.plane_y < 0, f"flat vinyl: master image is virtual (plane y={fv.plane_y:.3f} m)")
    ok(C.analyze(Params(rpm=20, field_angle_deg=0.5)) is None, "analysis is on-axis only")
    pt = C.analyze(Params(rpm=20, source="point", source_distance=30.0))
    ok(pt is not None and pt["ghost"].plane_y > Params(rpm=20).f_ghost, "point source at 30 m: image forms beyond the focal plane")

    # --- ghost seen at the master plane ---
    gm = C.ghost_at_master_plane(Params(rpm=20, oil_depth=0.0005, vinyl_curvature=4/7))
    fgm = Params(rpm=20).f_ghost; ym = C.master_focus(Params(rpm=20, oil_depth=0.0005, vinyl_curvature=4/7))
    expect = math.sqrt(0.8) * 0.95 * 0.5 * (ym - fgm) / fgm      # uniform-disk blur of a paraxial defocus
    ok(gm is not None and abs(gm.r80 - expect) / expect < 0.05, f"ghost at master plane: r80 {gm.r80*1e3:.0f} mm ~ geometric defocus {expect*1e3:.0f} mm")
    ok(abs(gm.energy_ratio_pct - 100*0.028/0.85) < 0.5, f"ghost/master energy ratio {gm.energy_ratio_pct:.2f} % ~ 3.29 %")
    ok(abs(gm.defocus - (gm.plane_y - fgm)) < 1e-6 and abs(gm.plane_y - ym) / ym < 0.02, f"defocus {gm.defocus:.3f} m = master best plane - ghost focus (best plane within 2 % of paraxial)")
    ok(C.ghost_at_master_plane(Params(rpm=20, vinyl_shape="flat")) is None, "no ghost-at-master readout for a virtual master image")
    gmf = C.ghost_at_master_plane(Params(rpm=20, vinyl_mode="floating", oil_depth=0.003))
    ok(gmf is not None and gmf.r80 < 0.01, f"floating sheet: ghost nearly focused at the master plane (r80 {gmf.r80*1e3:.2f} mm)")
    ok(C.ghost_at_master_plane(Params(rpm=20, field_angle_deg=0.2)) is None, "ghost-at-master is on-axis only")

    # --- liquids ---
    need = {"name", "n", "reflectivity", "density", "viscosity_cst", "note"}
    ok(set(C.LIQUIDS) == {"siliconeOil5k", "silicone100", "silicone10k", "silicone50k", "water", "glycerin", "cookingOil"}, "all seven liquids present: 5k/100/10k/50k silicone, water, glycerin, cooking oil")
    ok(all(need <= set(v) for v in C.LIQUIDS.values()) and next(iter(C.LIQUIDS)) == "siliconeOil5k", "every liquid has name, n, reflectivity, density, viscosity, note; the 5k oil stays first/default")
    ok(all(abs(v["reflectivity"] - ((v["n"] - 1) / (v["n"] + 1)) ** 2) < 0.0006 for v in C.LIQUIDS.values()), "surface reflectivity = Fresnel ((n-1)/(n+1))^2 for every liquid (5k oil: your 2.8 %)")
    ok(C.LIQUIDS["siliconeOil5k"]["reflectivity"] == 0.028 and abs(C.LIQUIDS["water"]["reflectivity"] - 0.0204) < 0.0003 and abs(C.LIQUIDS["glycerin"]["reflectivity"] - 0.0366) < 0.0003, "5k oil 2.8 %, water 2.04 %, glycerin 3.66 %")
    ok([C.LIQUIDS[k]["viscosity_cst"] for k in ("silicone100", "siliconeOil5k", "silicone10k", "silicone50k")] == [100.0, 5000.0, 10000.0, 50000.0], "silicone viscosity ladder 100 / 5k / 10k / 50k cSt")
    for k, lq in C.LIQUIDS.items():
        tr = C.trace_rays(Params(rpm=20, liquid=k), [[0.1, 2.0]], [[0.0, -1.0]])
        ok(abs(tr.ghost_b[0] - lq["reflectivity"]) < 1e-12, f"{lq['name']}: ghost brightness = its surface reflectivity ({lq['reflectivity']*100:.2f} %)")
    pw = Params(rpm=20, liquid="water", oil_depth=0.0005); nw = C.LIQUIDS["water"]["n"]
    kk, reach = C.solve_kappa(pw, 2.5)
    ok(reach and abs(kk - ((nw - 1) + 1 / 2.5) / nw) < 0.03, f"water needs a different curvature for the same 2.5x focus: kappa {kk:.3f} (thin-lens {((nw-1)+0.4)/nw:.3f}); 5k oil needs 0.571")
    po = Params(rpm=20, liquid="cookingOil", oil_depth=0.0005, vinyl_curvature=4 / 7); no = C.LIQUIDS["cookingOil"]["n"]
    ok(abs(C.master_focus(po) / po.f_ghost - 1 / (no * 4 / 7 - (no - 1))) / (1 / (no * 4 / 7 - (no - 1))) < 0.04, f"cooking oil (n={no}): master/ghost focal ratio follows 1/(n*kappa-(n-1)) = {1/(no*4/7-(no-1)):.2f}")
    st = {k: C.settle_time_scale(Params(rpm=30, liquid=k)) for k in C.LIQUIDS}
    ok(st["silicone100"]["lubrication"] < st["siliconeOil5k"]["lubrication"] < st["silicone10k"]["lubrication"] < st["silicone50k"]["lubrication"], "settling: thicker silicone oils are slower (lubrication scale)")
    ok(abs(st["silicone50k"]["lubrication"] / st["siliconeOil5k"]["lubrication"] - 10) < 0.01, "lubrication time scales linearly with viscosity")
    ok(st["water"]["total"] == st["water"]["ekman"] > st["water"]["lubrication"] and st["siliconeOil5k"]["total"] == st["siliconeOil5k"]["lubrication"], "water is limited by spin-up (Ekman), viscous oils by film redistribution (lubrication)")
    ok(C.settle_time_scale(Params(rpm=0))["ekman"] == 0 and C.settle_time_scale(Params(oil_depth=0.01))["lubrication"] < C.settle_time_scale(Params(oil_depth=0.003))["lubrication"], "settling falls steeply with oil depth (h^-3); no spin-up term at 0 RPM")
    ok(C.fmt_duration(0.25) == "250 ms" and C.fmt_duration(14) == "14 s" and C.fmt_duration(600) == "10 min" and C.fmt_duration(7 * 3600) == "7.0 h", "duration formatting")
    ok(Params(liquid="mercury").validate().liquid == "siliconeOil5k", "an unknown liquid key falls back to the default")
    rtw = C.report_text(Params(rpm=30, liquid="glycerin")); ok("Glycerin" in rtw and "3.66" in rtw and "1100 cSt" in rtw and "settling" in rtw, "report text shows liquid n, reflectance, viscosity and settling")

    # --- diagram ---
    d = C.build_diagram(Params(rpm=30, n_rays=41))
    ok(len(d.ghost) == 41 and len(d.master_out) == 41 and d.lost == 0, "diagram: 41 ghost + 41 master rays, none lost")
    ok(d.ghost_focus is not None and d.master_focus is not None and d.master_focus[1] > d.ghost_focus[1], "diagram: master focus above ghost focus for kappa=4/7")
    d2 = C.build_diagram(Params(rpm=30, vinyl_shape="flat", n_rays=41))
    ok(d2.master_focus[1] < 0 and len(d2.master_virtual) > 0, "diagram: flat vinyl -> virtual focus below dish with dashed back-extensions")
    ok(d2.bbox[2] < d2.master_focus[1], "diagram: view includes a nearby virtual focus")
    d3 = C.build_diagram(Params(rpm=0))
    ok(d3.ghost_focus is None and d3.master_focus is None, "diagram: 0 RPM has no focus markers")
    for pp in [Params(rpm=5), Params(rpm=120), Params(rpm=30, source="point"), Params(rpm=30, field_angle_deg=1.0), Params(rpm=30, vinyl_mode="floating")]:
        dd = C.build_diagram(pp)
        okk = all(np.all(np.isfinite(x)) for x in (dd.incident, dd.ghost, dd.master_out, dd.oil_surface, dd.vinyl)) and all(np.isfinite(dd.bbox))
        ok(okk, f"diagram finite for rpm={pp.rpm}, source={pp.source}, field={pp.field_angle_deg}, mode={pp.vinyl_mode}")

    rt = C.report_text(Params(rpm=30))
    ok("Master focus" in rt and "Ghost focus" in rt and "Ghost seen at the master plane" in rt and rt.isascii(), "report_text: ASCII report with both foci and ghost-at-master")
    ok("VIRTUAL" in C.report_text(Params(rpm=30, vinyl_shape="flat")), "report_text flags a virtual master focus")
    ok("not rotating" in C.report_text(Params(rpm=0)), "report_text handles 0 RPM")

    # --- tables / summary / io ---
    rows = C.design_table(Params(), [10, 20, 30])
    ok(len(rows) == 3 and rows[0]["f_ghost"] > rows[1]["f_ghost"] > rows[2]["f_ghost"], "design table: f decreases with RPM")
    sm = C.summary(Params(rpm=20, vinyl_shape="flat"))
    ok(sm["master_kind"] == "virtual" and sm["f_master"] < 0, "summary: master_kind virtual for flat vinyl")
    sc = C.export_rayoptics_scene(Params(rpm=33, vinyl_shape="flat"))
    lm = [o for o in sc["objs"] if o["type"] == "LiquidMirror"][0]
    ok(lm["rpm"] == 33 and lm["vinylShape"] == "flat" and lm["vinylMode"] == "underOil" and json.loads(json.dumps(sc)) == sc, "Ray Optics export: LiquidMirror props")
    q = Params(rpm=12.5, vinyl_shape="flat", source="point"); q2 = Params.from_dict(json.loads(json.dumps(q.to_dict())))
    ok(q == q2, "preset round trip")
    ok(Params.from_dict({"rpm": 5, "bogus": 1}).rpm == 5, "from_dict ignores unknown keys")
    ok(Params(oil_depth=0).validate().oil_depth >= 1e-4, "validate keeps oil depth >= 0.1 mm")

if __name__ == "__main__":
    test_all()
    print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED:\n  " + "\n  ".join(FAILS))
    raise SystemExit(1 if FAILS else 0)
