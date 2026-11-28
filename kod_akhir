import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from sympy import Eq, print_latex

# Fallback for display if running outside Jupyter Notebooks
try:
    from IPython.display import display
except ImportError:

    def display(expr):
        print(expr)


def automated_black_hole_engine():
    # 1. SETUP SYMBOLS (Unit natural G = c = 1)
    r, M, b = sp.symbols('r M b', positive=True, real=True)
    E, L = sp.symbols('E L', positive=True, real=True)
    A = sp.symbols('A')  # for kottler (cosmological constant)
    v = sp.symbols('v')
    Q = sp.symbols(
        'Q', positive=True, real=True
    )  # for reissner-nordstrom (charge)
    g = sp.symbols('g')  # for bardeen metric (the magnetic monopole charge)
    l = sp.symbols('l')  # for hayward (the fundamental length scale)
    Ads = sp.symbols('Ads')  # for sAds metric (the Ads curvature radius)
    a = sp.symbols('a')  # for kiselev metric (quintessence density)
    w = sp.symbols('w')  # for kiselev metric (equation of state)
    y = sp.symbols('y')  # for mannheim-kazanas (the conformal parameter)
    k = sp.symbols('k')  # for mannheim-kazanas (the conformal parameter)

    print('--- Pemilih Metrik Lohong Hitam (Berdasarkan Framework Tesis) ---')
    metrics = {
        '1': 'Schwarzschild (Standard)',
        '2': 'Reissner-Nordström (Bercas Q)',
        '3': 'Kottler / S-deSitter (Pemalar Lambda)',
        '4': 'Bardeen (Regular / Tanpa Singularity)',
        '5': 'Schwarzschild-Anti-de Sitter (SAdS)',
        '6': 'Hayward (Regular / Teras Quantum)',
        '7': 'Kiselev (Quintessence Fluid)',
        '8': 'Mannheim-Kazanas (Conformal Gravity)',
    }

    for key, name in metrics.items():
        print(f'{key}: {name}')

    choice = input('Pilih nombor metrik (1-8): ')
    print(
        f"\nMetrik yang dipilih ialah metrik {metrics.get(choice, 'Invalid Choice')}\n"
    )

    # All parameters are in units G = c = M = 1.
    params = {M: sp.Integer(1)}
    if choice == '1':
        f_r = 1 - 2 * M / r
    elif choice == '2':
        f_r = 1 - 2 * M / r + Q**2 / r**2
        params[Q] = sp.Rational(1, 2)
    elif choice == '3':
        f_r = 1 - 2 * M / r - (A * r**2 / 3)
        # Lambda = 1/1000 puts the cosmological horizon at ~54 M, so a static
        # observer at r = 20 M exists (with 1/100 it was at 16 M).
        params[A] = sp.Rational(1, 1000)
    elif choice == '4':
        f_r = 1 - (2 * M * r**2) / (r**2 + g**2) ** (sp.Rational(3, 2))
        params[g] = sp.Rational(1, 2)
    elif choice == '5':
        f_r = 1 - 2 * M / r + r**2 / Ads**2
        params[Ads] = sp.Integer(10)
    elif choice == '6':
        f_r = 1 - (2 * M * r**2) / (r**3 + 2 * M * l**2)
        # g^3 = 2 M l^2, so l = 1/4 gives g = 0.5
        params[l] = sp.Rational(1, 4)
    elif choice == '7':
        f_r = 1 - 2 * M / r - a / r ** (3 * w + 1)
        # a = 1/200 puts the quintessence horizon at ~198 M (with 1/20: 17.7 M)
        params[a] = sp.Rational(1, 200)
        params[w] = sp.Rational(-2, 3)
    elif choice == '8':
        f_r = 1 - 2 * M / r + y * r - k * r**2
        # The physical values (3e-28 cm^-1, 9.5e-54 cm^-2) are ~1e-22 in units
        # of M for a solar-mass hole, i.e. invisible. These are illustrative
        # values with a visible effect (cosmological horizon at ~69 M).
        params[y] = sp.Rational(1, 50)
        params[k] = sp.Rational(1, 2000)
    else:
        print('Pilihan tidak sah.')
        return

    # =====================================================================
    # DYNAMIC HORIZON CALCULATOR
    # =====================================================================
    f_r_numeric = f_r.subs(params)
    f_r_func = sp.lambdify(r, f_r_numeric, modules='numpy')

    df_func = sp.lambdify(r, sp.diff(f_r_numeric, r), modules='numpy')

    def find_all_horizons(f_num, df_num, r_min=1e-4, r_max=1e4, tol=1e-10):
        """All positive real horizons, i.e. roots of f(r) = 0, as a sorted list
        of (radius, kind):
            '-+' : f goes from negative to positive moving outward
            '+-' : f goes from positive to negative moving outward
            '0+' : degenerate (double) root, f touches 0 from above (extremal:
                   e.g. Cauchy and event horizons coincide)
            '0-' : degenerate (double) root, f touches 0 from below (Nariai-
                   type: event and cosmological horizons coincide)
        Method: split the radius axis at the critical points of f (f' = 0).
        Between two critical points f is monotonic, so it has at most one root,
        found with brentq if f changes sign. A critical point with |f| <= tol
        is a degenerate horizon (this also resolves near-extremal cases where
        the two roots are almost on top of each other)."""
        rr = np.geomspace(r_min, r_max, 60000)
        with np.errstate(all='ignore'):
            dff = np.asarray(df_num(rr), dtype=float)
        idx = np.where(
            ((dff[:-1] < 0) & (dff[1:] >= 0)) | ((dff[:-1] > 0) & (dff[1:] <= 0))
        )[0]
        crit = [
            brentq(df_num, rr[i], rr[i + 1], xtol=1e-14, rtol=1e-14) for i in idx
        ]
        edges = [r_min] + crit + [r_max]
        vals, degenerate = [], []
        for k_, e_ in enumerate(edges):
            v_ = float(f_num(e_))
            if 0 < k_ < len(edges) - 1 and abs(v_) <= tol:
                f_hi, f_lo = f_num(e_ * (1 + 1e-3)), f_num(e_ * (1 - 1e-3))
                if f_hi > 0 and f_lo > 0:
                    degenerate.append((e_, '0+'))
                elif f_hi < 0 and f_lo < 0:
                    degenerate.append((e_, '0-'))
                v_ = 0.0  # no sign change is counted at a degenerate root
            vals.append(v_)
        found = list(degenerate)
        for (lo_, hi_), (f_lo_, f_hi_) in zip(
            zip(edges[:-1], edges[1:]), zip(vals[:-1], vals[1:])
        ):
            if f_lo_ * f_hi_ < 0:
                root = brentq(f_num, lo_, hi_, xtol=1e-14, rtol=1e-14)
                found.append((root, '-+' if f_lo_ < 0 else '+-'))
        return sorted(found)

    horizon_roots = find_all_horizons(f_r_func, df_func)

    # event horizon = first root where f goes - -> + moving outward, or the
    # degenerate root of an extremal hole (f touches 0 from above)
    cand_roots = [rt for rt, d_ in horizon_roots if d_ in ('-+', '0+')]
    if not cand_roots:
        if any(d_ == '0-' for _, d_ in horizon_roots):
            raise RuntimeError(
                'Degenerate horizon with f <= 0 (Nariai-type limit): the static '
                'region has collapsed, so there is no observer region.'
            )
        raise RuntimeError('No event horizon found for these parameters.')
    r_h_val = cand_roots[0]
    # outer (cosmological / quintessence) horizon = first + -> - crossing
    # beyond the event horizon, or None
    outer_roots = [rt for rt, d_ in horizon_roots if d_ == '+-' and rt > r_h_val]
    r_edge = outer_roots[0] if outer_roots else None

    def name_horizon(rt, d_):
        if rt == r_h_val:
            if d_ == '0+':
                return 'event horizon (extremal: Cauchy = event, double root)', 'event'
            return 'event horizon', 'event'
        if d_ == '0+':
            return 'degenerate inner horizon (double root)', 'extremal'
        if d_ == '0-':
            return 'degenerate horizon (event = cosmological, double root)', 'nariai'
        if d_ == '+-':
            if rt < r_h_val:
                return 'Cauchy (inner) horizon', 'Cauchy'
            return 'cosmological (outer) horizon', 'cosm'
        if rt < r_h_val:
            return 'inner root (f: - -> +)', 'inner'
        return 'outer root (f: - -> +)', 'outer'

    print("--- horizons (all positive real roots of f(r) = 0) ---")
    used_tags = {}
    for rt, d_ in horizon_roots:
        long_name, tag = name_horizon(rt, d_)
        used_tags[tag] = used_tags.get(tag, 0) + 1
        sym_name = f'r_{tag}' + (str(used_tags[tag]) if used_tags[tag] > 1 else '')
        print(f'  {long_name:<58s} r = {rt:.10f} M')
        display(Eq(sp.symbols(sym_name), rt))
        print_latex(Eq(sp.symbols(sym_name), rt))
    r_max_txt = f'{r_edge:.6f} M' if r_edge is not None else 'infinity'
    print(f'  static region (f > 0): {r_h_val:.6f} M < r < {r_max_txt}')
    print("\n")

    # =====================================================================
    # 1. DEFINE SYMBOLIC VARIABLES
    # =====================================================================
    t_dot, r_dot, phi_dot = sp.symbols('t_dot r_dot phi_dot', real=True)
    dr_dphi = sp.symbols('dr_dphi')
    lagrangian = sp.symbols('lagrangian')
    r_dot_square = sp.symbols('r_dot_square')
    dr_dphi_square = sp.symbols('dr_dphi_square')
    lapse = sp.symbols('lapse')

    print("--- lapse function ---")
    display(Eq(lapse, f_r))
    print_latex(Eq(lapse, f_r))
    print("\n")

    # =====================================================================
    # 2. DERIVE THE LAGRANGIAN
    # =====================================================================
    L_expr = 0.5 * (-f_r * t_dot**2 + (1 / f_r) * r_dot**2 + r**2 * phi_dot**2)

    print("--- 1. LAGRANGIAN (L) ---")
    display(Eq(lagrangian, L_expr))
    print_latex(Eq(lagrangian, L_expr))
    print("\n")

    # =====================================================================
    # 3. DERIVE CONSTANTS OF MOTION (E and L)
    # =====================================================================
    p_t = sp.diff(L_expr, t_dot)
    eq_E = sp.Eq(p_t, -E)
    t_dot_sol = sp.solve(eq_E, t_dot)[0]

    p_phi = sp.diff(L_expr, phi_dot)
    eq_L = sp.Eq(p_phi, L)
    phi_dot_sol = sp.solve(eq_L, phi_dot)[0]

    print("--- 2. CONSTANTS OF MOTION ---")
    display(Eq(t_dot, t_dot_sol))
    print_latex(Eq(t_dot, t_dot_sol))
    print("\n")
    display(Eq(phi_dot, phi_dot_sol))
    print_latex(Eq(phi_dot, phi_dot_sol))
    print("\n")

    # =====================================================================
    # 4. DERIVE RADIAL VELOCITY AND EFFECTIVE POTENTIAL
    # =====================================================================
    L_subbed = L_expr.subs({t_dot: t_dot_sol, phi_dot: phi_dot_sol})

    eq_r_dot = sp.Eq(L_subbed * 2, 0)
    r_dot_squared_sol = sp.solve(eq_r_dot, r_dot**2)[0]

    print("--- 3. RADIAL VELOCITY (r_dot^2) ---")
    display(Eq(r_dot_square, r_dot_squared_sol))
    print_latex(Eq(r_dot_square, r_dot_squared_sol))
    print("\n")

    V_r = f_r / r**2

    print("--- 4. EFFECTIVE POTENTIAL V(r) ---")
    display(Eq(v, V_r))
    print_latex(Eq(v, V_r))
    print("\n")

    # =====================================================================
    # 5. FIND THE PHOTON SPHERE AND CRITICAL IMPACT PARAMETER
    # =====================================================================
    dV_dr = sp.diff(V_r, r)
    display(dV_dr)
    dV_num = sp.lambdify(r, dV_dr.subs(params), modules='numpy')
    V_num = sp.lambdify(r, V_r.subs(params), modules='numpy')

    def find_photon_sphere(dV_f, r_hor, r_out_hor):
        """First maximum of V(r) outside the horizon (dV/dr: + -> -)."""
        r_hi = 0.999 * r_out_hor if r_out_hor is not None else 200.0
        rr = np.geomspace(r_hor * (1 + 1e-6), r_hi, 20000)
        with np.errstate(all='ignore'):
            dv = np.asarray(dV_f(rr), dtype=float)
        idx = np.where((dv[:-1] > 0) & (dv[1:] <= 0))[0]
        if idx.size == 0:
            raise RuntimeError('No photon sphere found for these parameters.')
        return brentq(dV_f, rr[idx[0]], rr[idx[0] + 1], xtol=1e-14, rtol=1e-14)

    # full-precision numerical values (used by every simulation)
    r_ph_val = find_photon_sphere(dV_num, r_h_val, r_edge)
    b_crit = 1.0 / np.sqrt(float(V_num(r_ph_val)))

    # exact symbolic form, only for metrics where dV/dr = 0 is low order
    r_ph_final = sp.Float(r_ph_val, 15)
    b_crit_final = sp.Float(b_crit, 15)
    if choice in {'1', '2', '3', '5'}:
        try:
            r_ph_solutions = sp.solve(dV_dr.subs(params), r)
            display(r_ph_solutions)
            r_ph_sym = max(
                [s_ for s_ in r_ph_solutions if s_.is_real and float(s_) > r_h_val],
                key=float,
            )
            V_max = V_r.subs(params).subs(r, r_ph_sym)
            b_crit_sym = sp.simplify(1 / sp.sqrt(V_max))
            r_ph_final, b_crit_final = r_ph_sym, b_crit_sym
            print('\n[Status: Analytical Derivation Successful]')
        except (ValueError, TypeError, AttributeError):
            print('\n[Status: Analytical derivation failed. Using numerical values.]')
    else:
        print('\n[Status: Numerical solution (analytical form too complex).]')

    print("--- 5. OPTICAL BOUNDARIES ---")
    print(f"Photon Sphere radius (r_ph): {r_ph_final}  = {r_ph_val:.12f}")
    display(Eq(r, r_ph_final))
    print_latex(Eq(r, r_ph_final))
    print("\n")
    print(f"Critical Impact Parameter (b_crit): {b_crit_final}  = {b_crit:.12f}")
    display(Eq(b, b_crit_final))
    print_latex(Eq(b, b_crit_final))
    print("\n")

    # =====================================================================
    # 6. DERIVE THE ORBITAL EQUATION (dr/dphi)^2 AND dr/dphi
    # =====================================================================
    dr_dphi_squared = r_dot_squared_sol / (phi_dot_sol**2)
    dr_dphi_squared_b = dr_dphi_squared.subs(E**2, (L / b) ** 2)
    dr_dphi_squared_final = sp.simplify(dr_dphi_squared_b)
    dr_dphi_final = sp.sqrt(dr_dphi_squared_final)

    print("--- 6. ORBITAL EQUATION (dr/dphi)^2 ---")
    display(Eq(dr_dphi_square, dr_dphi_squared_final))
    print_latex(Eq(dr_dphi_square, dr_dphi_squared_final))
    print("\n")
    print("--- 7. ODE FOR SOLVER (dr/dphi) ---")
    display(Eq(dr_dphi, dr_dphi_final))
    print_latex(Eq(dr_dphi, dr_dphi_final))
    print("\n")

    # ==========================================
    # Simulation setup
    # ==========================================
    u_sym = sp.symbols('u', positive=True)
    f_u = f_r.subs(r, 1 / u_sym)
    H_u = f_u * u_sym**2
    dH_du = sp.diff(H_u, u_sym)
    rhs = -sp.Rational(1, 2) * dH_du

    rhs_numeric = rhs.subs(params)
    u_double_prime = sp.lambdify(u_sym, rhs_numeric, modules='numpy')
    f_u_func = sp.lambdify(u_sym, f_u.subs(params), modules='numpy')

    # ------------------------------------------------------------------
    # Ray integrator shared by all simulations: adaptive DOP853 on
    # u(phi), with capture/escape handled as solver events.
    # ------------------------------------------------------------------
    def integrate_ray(
        u0, up0, phi0, r_capture, r_out, phi_span, rtol=1e-12, atol=1e-14
    ):
        def rhs_ode(phi, s):
            return [s[1], u_double_prime(s[0])]

        def hit_horizon(phi, s):
            return s[0] - 1.0 / r_capture

        hit_horizon.terminal, hit_horizon.direction = True, +1

        def leave(phi, s):
            return s[0] - 1.0 / r_out

        leave.terminal, leave.direction = True, -1  # only while u is falling

        sol = solve_ivp(
            rhs_ode,
            (phi0, phi0 + phi_span),
            [u0, up0],
            method='DOP853',
            rtol=rtol,
            atol=atol,
            events=(hit_horizon, leave),
            dense_output=True,
        )
        if sol.t_events[0].size:
            status = 'captured'
        elif sol.t_events[1].size:
            status = 'escaped'
        else:
            status = 'unresolved'
        return sol, status

    # static observer used by Simulations 1 and 3 (must lie inside the
    # static region, where f > 0)
    r_obs = 20.0 if (r_edge is None or r_edge > 40.0) else 0.5 * r_edge
    f_obs = float(f_u_func(1.0 / r_obs))
    is_flat = abs(float(f_u_func(1e-3)) - 1.0) < 1e-2  # f -> 1 far away?
    sin_alpha_c = b_crit * np.sqrt(f_obs) / r_obs
    if not (0 < sin_alpha_c < 1):
        raise RuntimeError('b_crit is not visible from the chosen observer radius.')
    # angle between the critical ray and the radial direction, as measured
    # by a static observer:  sin(alpha) = b * sqrt(f(r_obs)) / r_obs
    alpha_crit = np.arcsin(sin_alpha_c)

    # ==========================================
    # --- VALIDATION (numerical self-checks) ---
    # ==========================================
    print('--- VALIDATION ---')

    def report(label, err, tol):
        flag = 'PASS' if err <= tol else 'FAIL'
        print(f'  [{flag}] {label}: {err:.3e} (tol {tol:.0e})')

    # (a) photon sphere is a stationary point of V
    report(
        'photon sphere: |V\'(r_ph)| r_ph^3',
        abs(float(dV_num(r_ph_val))) * r_ph_val**3,
        1e-9,
    )

    # (b) closed-form references where they exist
    ref = None
    if choice == '1':
        ref = (3.0, 3.0 * np.sqrt(3.0))
    elif choice == '2':
        q_ch = float(params[Q])
        rp_ = (3.0 + np.sqrt(9.0 - 8.0 * q_ch**2)) / 2.0
        ref = (rp_, 1.0 / np.sqrt(1 / rp_**2 - 2 / rp_**3 + q_ch**2 / rp_**4))
    elif choice == '3':
        ref = (3.0, 1.0 / np.sqrt(1 / 27.0 - float(params[A]) / 3.0))
    elif choice == '5':
        ref = (3.0, 1.0 / np.sqrt(1 / 27.0 + 1.0 / float(params[Ads]) ** 2))
    if ref is not None:
        report('r_ph vs closed form', abs(r_ph_val - ref[0]), 1e-10)
        report('b_crit vs closed form', abs(b_crit - ref[1]), 1e-10)
    else:
        print('  [n/a ] no closed form for this metric')

    # (c) conservation of b = L/E along a ray: b^2 (u'^2 + f u^2) = 1
    b_test = 1.3 * b_crit
    u0_t = 1.0 / r_obs
    up0_t = np.sqrt(1.0 / b_test**2 - f_obs * u0_t**2)
    sol_t, _ = integrate_ray(u0_t, up0_t, 0.0, r_h_val, 2 * r_obs, 20 * np.pi)
    ph_t = np.linspace(0.0, sol_t.t[-1], 2000)
    st_t = sol_t.sol(ph_t)
    resid = np.max(
        np.abs(b_test**2 * (st_t[1] ** 2 + f_u_func(st_t[0]) * st_t[0] ** 2) - 1.0)
    )
    report('conservation of b along a ray', resid, 1e-9)

    # (d) convergence under tolerance refinement (near-critical ray)
    b_conv = 1.05 * b_crit
    up0_c = np.sqrt(1.0 / b_conv**2 - f_obs * u0_t**2)
    sol_a, _ = integrate_ray(
        u0_t, up0_c, 0.0, r_h_val, 2 * r_obs, 20 * np.pi, rtol=1e-10, atol=1e-13
    )
    sol_b, _ = integrate_ray(
        u0_t, up0_c, 0.0, r_h_val, 2 * r_obs, 20 * np.pi, rtol=1e-12, atol=1e-14
    )
    report(
        'tolerance refinement 1e-10 -> 1e-12 (end angle)',
        abs(sol_a.t[-1] - sol_b.t[-1]),
        1e-7,
    )

    # (e) weak-field light bending vs 4M/b + 15 pi M^2/(4 b^2) + 128 M^3/(3 b^3)
    if choice == '1':
        b_w, r0_w = 100.0, 1e5
        u0_w = 1.0 / r0_w
        sol_w, _ = integrate_ray(
            u0_w,
            np.sqrt(1.0 / b_w**2 - float(f_u_func(u0_w)) * u0_w**2),
            0.0,
            r_h_val,
            r0_w * (1 + 1e-9),
            4 * np.pi,
            rtol=1e-13,
            atol=1e-16,
        )
        defl = sol_w.t[-1] - np.pi + 2.0 * np.arcsin(b_w / r0_w)
        series = 4 / b_w + 15 * np.pi / (4 * b_w**2) + 128 / (3 * b_w**3)
        report('weak-field deflection vs series (b = 100 M)', abs(defl - series), 1e-5)
    else:
        print('  [n/a ] weak-field deflection check (Schwarzschild only)')
    print('\n')

    # ==========================================
    # PUBLICATION SETTINGS
    # ==========================================
    plt.style.use('default')
    plt.rcParams.update(
        {
            'font.size': 11,
            'axes.labelsize': 12,
            'legend.fontsize': 10,
            'mathtext.fontset': 'cm',
            'pdf.fonttype': 42,
            'figure.dpi': 100,
        }
    )
    # Okabe-Ito colour-blind-safe palette
    COL = {
        'captured': '#E69F00',
        'escaped': '#0072B2',
        'critical': '#D55E00',
    }

    # Critical ray (used by Simulations 1 and 2). The exact b = b_crit ray only
    # approaches the photon sphere and never reaches the horizon, and it is an
    # unstable orbit. It is drawn with b a hair below b_crit (crit_nudge, so
    # rounding cannot throw it off the capture side) and stopped after
    # crit_phi_cap radians of azimuth: it follows the photon ring for about one
    # turn and ends there, without drifting off or falling in.
    crit_nudge = 1e-8
    crit_phi_cap = 3 * np.pi

    def save_fig(fig_obj, name):
        fig_obj.savefig(name + '.png', dpi=300, bbox_inches='tight', facecolor='white')
        fig_obj.savefig(name + '.pdf', bbox_inches='tight')

    # ==========================================
    # --- SIMULATION 1: NULL GEODESICS SEEN BY A STATIC OBSERVER ---
    # ==========================================
    # Photons are shot back from a static observer at r = r_obs. They are
    # parametrised by the angle alpha the observer measures from the radial
    # direction, sin(alpha) = b sqrt(f)/r_obs, i.e. uniformly in the observer's
    # sky instead of uniformly in b.
    theta_crit_deg = np.degrees(alpha_crit)

    def trace_photon(alpha, phi_span=20 * np.pi):
        u0 = 1.0 / r_obs
        up0 = np.sqrt(f_obs) / np.tan(alpha) / r_obs  # = sqrt(1/b^2 - f u0^2)
        sol, status = integrate_ray(
            u0,
            up0,
            0.0,
            r_h_val,
            2.0 * r_obs,
            phi_span,
        )
        phi = np.linspace(0.0, sol.t[-1], 4000)
        rad = 1.0 / sol.sol(phi)[0]
        return rad * np.cos(phi), rad * np.sin(phi), status

    alpha_captured = np.linspace(np.radians(0.5), alpha_crit * (1 - 1e-3), 45)
    alpha_escaped = np.concatenate(
        [
            alpha_crit * (1 + np.geomspace(3e-3, 0.05, 8)),  # loops near b_crit
            np.linspace(alpha_crit * 1.06, min(2.2 * alpha_crit, np.radians(80)), 55),
        ]
    )

    fig1, ax1 = plt.subplots(figsize=(8, 8), facecolor='white')
    print('Firing photons...')

    for al in alpha_captured:
        x_arr, y_arr, _ = trace_photon(al)
        ax1.plot(x_arr, y_arr, color=COL['captured'], alpha=0.55, linewidth=0.9)
    for al in alpha_escaped:
        x_arr, y_arr, _ = trace_photon(al)
        ax1.plot(x_arr, y_arr, color=COL['escaped'], alpha=0.55, linewidth=0.9)

    theta = np.linspace(0, 2 * np.pi, 721)
    ax1.fill(
        r_h_val * np.cos(theta), r_h_val * np.sin(theta), color='black', zorder=5
    )
    ax1.plot(
        r_ph_val * np.cos(theta),
        r_ph_val * np.sin(theta),
        color='black',
        linestyle='--',
        linewidth=1.3,
        zorder=6,
    )

    # critical ray: follows the photon ring for ~one turn (see crit_phi_cap)
    b_c_nudged = b_crit * (1 - crit_nudge)
    al_c = np.arcsin(b_c_nudged * np.sqrt(f_obs) / r_obs)
    x_c, y_c, _ = trace_photon(al_c, phi_span=crit_phi_cap)
    ax1.plot(x_c, y_c, color=COL['critical'], linewidth=2, zorder=10)
    ax1.plot([r_obs], [0], 'ko', ms=5, zorder=11, clip_on=False)

    ax1.legend(
        handles=[
            Line2D([], [], color=COL['captured'], label='captured'),
            Line2D([], [], color=COL['escaped'], label='escaped'),
            Line2D(
                [],
                [],
                color=COL['critical'],
                lw=2,
                label=(
                    f'critical ray ($b_{{crit}}={b_crit:.3f}M$, '
                    f'$\\alpha_{{crit}}={theta_crit_deg:.2f}^\\circ$)'
                ),
            ),
            Line2D(
                [], [], color='k', ls='--', label=f'photon sphere ({r_ph_val:.2f}M)'
            ),
            Line2D(
                [],
                [],
                color='k',
                lw=6,
                label=f'event horizon ({r_h_val:.2f}M)',
            ),
        ],
        loc='upper left',
        framealpha=0.9,
    )
    ax1.set_title(
        f'Null geodesics seen by a static observer at $r={r_obs:.0f}M$\n'
        f'{metrics[choice]}',
        fontsize=12,
    )
    ax1.set_xlabel('$x/M$')
    ax1.set_ylabel('$y/M$')
    ax1.set_xlim(-22, 22)
    ax1.set_ylim(-22, 22)
    ax1.tick_params(direction='in', top=True, right=True)
    ax1.set_aspect('equal', adjustable='box')
    fig1.tight_layout()
    save_fig(fig1, f'null_geodesics_{choice}')
    plt.show()
    plt.close(fig1)

    # ==========================================
    # SIMULATION 2: PARALLEL RAY TRACING (WHITE BACKGROUND)
    # ==========================================
    # 'safe' = colour-blind-safe palette, 'paper' = yellow/red/blue of Fig. 2
    SIM2_PALETTE = 'safe'
    if SIM2_PALETTE == 'paper':
        c_cap, c_esc, c_crit = 'yellow', 'red', 'blue'
    else:
        c_cap, c_esc, c_crit = COL['captured'], COL['escaped'], COL['critical']
    lim = 11
    loop_offsets = (0.05,)  # extra escaped ray(s) at b_crit + offset that wind
    #                         ~360 deg around the hole; () removes them

    # Beam definition. Each ray starts at (x_launch, y0) travelling exactly in
    # the -x direction *as drawn*, so the beam is parallel on the launch plane
    # by construction. Which plane(s) to use:
    #   * asymptotically flat metrics: x = 1000 M (true parallel rays from
    #     infinity), one panel;
    #   * metrics WITH a cosmological/quintessence horizon (Kottler, Kiselev,
    #     Mannheim-Kazanas): two panels for comparison, (a) a beam launched far
    #     away at x = 1000 M, beyond the outer horizon, and (b) a beam launched
    #     on the plane x = 15 M inside the static region;
    #   * other non-flat metrics (SAdS): one panel on x = 15 M.
    # Rays launched beyond the outer horizon are geometric: the orbit equation
    # u(phi) is regular there, but no static observer exists at that radius.
    if is_flat:
        beams = [(1000.0, 40.0)]
    elif r_edge is not None:
        beams = [(1000.0, 40.0), (min(15.0, 0.5 * r_edge), 60.0)]
    else:
        beams = [(15.0, 60.0)]

    def make_beam(x_launch, r_out_par):
        """Return (y_for_b, trace) for the beam launched on x = x_launch."""

        def b_of_y(y0):
            """Impact parameter b = L/E of the ray launched at (x_launch, y0)."""
            u0 = 1.0 / np.hypot(x_launch, y0)
            return 1.0 / np.sqrt((u0 * x_launch / y0) ** 2 + f_u_func(u0) * u0**2)

        def y_for_b(b_target):
            return brentq(
                lambda t_: b_of_y(t_) - b_target, 1e-3, 30.0, xtol=1e-14, rtol=1e-14
            )

        def trace(y0, phi_span=20 * np.pi):
            phi0 = np.arctan2(y0, x_launch)
            u0 = 1.0 / np.hypot(x_launch, y0)
            # drawn direction -x  <=>  u' = u cot(phi0) = u * x_launch / y0
            sol, status = integrate_ray(
                u0, u0 * x_launch / y0, phi0, r_h_val, r_out_par, phi_span
            )
            phi = np.linspace(phi0, sol.t[-1], 4000)
            rad = 1.0 / sol.sol(phi)[0]
            return rad * np.cos(phi), rad * np.sin(phi), status

        return y_for_b, trace

    def draw_beam(ax_b, x_launch, r_out_par):
        """Draw one beam on ax_b; returns the launch height of the critical ray."""
        y_for_b, trace = make_beam(x_launch, r_out_par)
        y_crit_beam = y_for_b(b_crit)

        for y0 in np.linspace(0.1, y_crit_beam - 0.02, 23):
            x_tr, y_tr, _ = trace(y0)
            ax_b.plot(x_tr, y_tr, color=c_cap, linewidth=0.9, zorder=2)

        if 10.5 > y_crit_beam + 0.17:
            for y0 in np.linspace(y_crit_beam + 0.17, 10.5, 30):
                x_tr, y_tr, _ = trace(y0)
                ax_b.plot(x_tr, y_tr, color=c_esc, linewidth=0.8, zorder=3)

        for off in loop_offsets:
            x_tr, y_tr, _ = trace(y_for_b(b_crit + off))
            ax_b.plot(x_tr, y_tr, color=c_esc, linewidth=0.8, zorder=3)

        x_c, y_c, crit_status = trace(
            y_for_b(b_crit * (1 - crit_nudge)), phi_span=crit_phi_cap
        )
        ax_b.plot(x_c, y_c, color=c_crit, linewidth=1.8, zorder=4)

        ax_b.fill(
            r_h_val * np.cos(theta), r_h_val * np.sin(theta), color='black', zorder=5
        )
        ax_b.plot(
            r_ph_val * np.cos(theta),
            r_ph_val * np.sin(theta),
            color='black',
            linestyle='--',
            linewidth=1.3,
            zorder=6,
        )
        ax_b.axhline(0, color='black', linewidth=0.6, zorder=1)
        ax_b.axvline(0, color='black', linewidth=0.6, zorder=1)
        ax_b.set_xlabel('$x/M$')
        ax_b.set_ylabel('$y/M$')
        ax_b.set_xlim(-lim, lim)
        ax_b.set_ylim(-lim, lim)
        ax_b.set_xticks([-10, -5, 0, 5, 10])
        ax_b.set_yticks([-10, -5, 0, 5, 10])
        ax_b.tick_params(direction='in', top=True, right=True)
        ax_b.set_aspect('equal')
        return y_crit_beam

    n_beams = len(beams)
    fig2, axes2 = plt.subplots(
        1, n_beams, figsize=(7 * n_beams, 7.4), facecolor='white', squeeze=False
    )
    print('--- Simulation 2: critical ray launch height y_crit '
          f'(b_crit = {b_crit:.4f} M) ---')
    for k_b, (ax_b, (x_l, r_o)) in enumerate(zip(axes2[0], beams)):
        y_cb = draw_beam(ax_b, x_l, r_o)
        if is_flat:
            note = 'beam from infinity'
        elif x_l >= 1000.0:
            note = f'beam from far away ($x={x_l:.0f}M$, beyond the outer horizon)'
        else:
            note = f'beam parallel on the plane $x={x_l:.0f}M$ (static region)'
        tag = f'({"abcd"[k_b]}) ' if n_beams > 1 else ''
        ax_b.set_title(f'{tag}{note}\n$y_{{crit}}={y_cb:.3f}M$', fontsize=11)
        print(f'  beam on x = {x_l:.0f} M: y_crit = {y_cb:.4f} M')
    fig2.suptitle(f'Parallel light rays: {metrics[choice]}', fontsize=13)
    fig2.tight_layout()
    save_fig(fig2, f'parallel_rays_{choice}')
    plt.show()
    plt.close(fig2)

    # ==========================================
    # SIMULATION 3: OBSERVED INTENSITY / SHADOW (WHITE PAPER THEME)
    # ==========================================
    # Optically thin, static, spherically symmetric accretion with emissivity
    # j = r^-2 (frequency integrated). Along each backward ray, with static
    # emitters (g = sqrt(f(r)/f_obs), proper length dl = r^2 dphi / (b sqrt f)):
    #     I(b) = int g^4 j dl = (1 / (f_obs^2 b)) int f^(3/2) dphi
    # integrated from the observer to the horizon (captured rays) or out to
    # the end of the emitting region (escaping rays). The shadow edge, photon
    # ring and inner dark region all come out of this, nothing is imposed.
    # Asymptotically flat metrics: emission out to infinity. Otherwise the
    # emitting region is cut at R_EMIT (and only exists where f > 0).
    if is_flat:
        R_EMIT = None
    elif r_edge is not None:
        R_EMIT = min(30.0, 0.8 * r_edge)
    else:
        R_EMIT = 12.0  # no outer horizon but f grows without bound (SAdS)
    u_cut = 0.0 if R_EMIT is None else 1.0 / R_EMIT
    r_end = 1e6 if R_EMIT is None else R_EMIT
    trapz = getattr(np, 'trapezoid', None) or np.trapz

    b_lim = 0.98 * r_obs / np.sqrt(f_obs)  # largest b the observer can see
    fov = min(15.0, b_lim)
    if R_EMIT is not None:
        fov = min(fov, 0.75 * R_EMIT)  # beyond this rays miss the emitting region

    def observed_intensity(b_val):
        u0 = 1.0 / r_obs
        up0 = np.sqrt(max(1.0 / b_val**2 - f_obs * u0**2, 0.0))
        sol, _ = integrate_ray(
            u0, up0, 0.0, r_h_val * (1 + 1e-9), r_end, 60.0, rtol=1e-10, atol=1e-13
        )
        phi = np.linspace(0.0, sol.t[-1], 3000)
        uu = sol.sol(phi)[0]
        ff = np.asarray(f_u_func(uu), dtype=float)
        integrand = np.where((uu >= u_cut) & (ff > 0), np.maximum(ff, 0.0) ** 1.5, 0.0)
        return trapz(integrand, phi) / (f_obs**2 * b_val)

    # impact parameters: uniform grid + dense clusters on both sides of b_crit
    # (the photon ring is a logarithmic divergence at b_crit)
    near = np.geomspace(1e-9, 0.3, 110)
    b_nodes = np.concatenate(
        [np.linspace(1e-3, fov, 420), b_crit * (1 - near), b_crit * (1 + near)]
    )
    b_nodes = np.unique(b_nodes[(b_nodes > 0) & (b_nodes <= fov)])
    print(f'Computing observed intensity ({b_nodes.size} rays)...')
    I_nodes = np.array([observed_intensity(bb) for bb in b_nodes])

    # Display look.
    #   'old'      : like the original figure: black shadow, dark red field, thin
    #                bright ring. DISPLAY choice: the shadow interior (b < b_crit)
    #                is blanked to black. In the physical model it is not dark
    #                (about 0.22 of the ring peak: strongly redshifted light from
    #                the inbound leg), so state this in the caption.
    #   'physical' : plain I/I_max on a linear scale, nothing blanked.
    SIM3_LOOK = 'old'
    SIM3_GAMMA = 1.5  # power-law exponent used by the 'old' look (1.0 = linear)
    SIM3_VMAX = 0.9  # colour scale runs 0 .. SIM3_VMAX (old code: 0.9)
    resolution = 600  # gouraud interpolates between pixels, so 600 is plenty
    x_grid = np.linspace(-fov, fov, resolution)
    X, Y = np.meshgrid(x_grid, x_grid)
    B = np.hypot(X, Y)
    image = np.interp(B, b_nodes, I_nodes)
    image = image / np.max(image)

    if SIM3_LOOK == 'old':
        image_plot = np.where(B < b_crit, 0.0, image)  # blank the shadow
        gamma_plot = SIM3_GAMMA
        cbar_label = (
            'Normalized Relative Intensity ($I/I_{max}$)\n'
            f'(shadow blanked, $\\gamma={SIM3_GAMMA:g}$)'
        )
    else:
        image_plot, gamma_plot = image, 1.0
        cbar_label = 'Normalized Relative Intensity ($I/I_{max}$)'

    fig3, ax3 = plt.subplots(figsize=(8, 7), facecolor='white')
    ax3.set_facecolor('black')
    # Gouraud shading smooths colour between grid points (as in the old code).
    # rasterized=True keeps the PDF small: the mesh becomes a bitmap while the
    # axes and text stay vector.
    im = ax3.pcolormesh(
        X,
        Y,
        image_plot,
        cmap=plt.cm.afmhot,
        norm=PowerNorm(gamma=gamma_plot, vmin=0.0, vmax=SIM3_VMAX),
        shading='gouraud',
        rasterized=True,
    )
    cbar = fig3.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)
    model_note = (
        'emission to infinity'
        if R_EMIT is None
        else f'emission cut at $r={R_EMIT:.0f}M$'
    )
    ax3.set_title(
        f'{metrics[choice]}\nstatic spherical accretion, $j\\propto r^{{-2}}$, '
        f'observer at $r={r_obs:.0f}M$, {model_note}',
        fontsize=11,
    )
    ax3.set_xlabel('$b_x/M$')
    ax3.set_ylabel('$b_y/M$')
    ax3.tick_params(direction='in', top=True, right=True)
    ax3.set_aspect('equal')
    fig3.tight_layout()
    save_fig(fig3, f'bh_shadow_{choice}')
    plt.show()
    plt.close(fig3)

    # ==========================================
    # SIMULATION 4: EFFECTIVE POTENTIAL GRAPH (WHITE BACKGROUND)
    # ==========================================
    r_plot_max = 15.0 if r_edge is None else min(15.0, 0.95 * r_edge)
    r_arr = np.linspace(r_h_val * 1.001, r_plot_max, 2000)
    V_arr = f_r_func(r_arr) / r_arr**2
    V_peak = 1.0 / b_crit**2

    fig4, ax4 = plt.subplots(figsize=(8, 5), facecolor='white')
    ax4.plot(
        r_arr,
        V_arr,
        color=COL['escaped'],
        linewidth=2,
        label=r'$V_{\rm eff}(r)=f(r)/r^{2}$',
    )
    ax4.scatter([r_ph_val], [V_peak], color=COL['critical'], s=60, zorder=5)
    ax4.axvline(
        r_ph_val,
        color=COL['critical'],
        linestyle='--',
        alpha=0.8,
        label=f'photon sphere ($r={r_ph_val:.3f}M$)',
    )
    ax4.axhline(
        V_peak,
        color='gray',
        linestyle='--',
        alpha=0.7,
        label=rf'$1/b_{{crit}}^2$  ($b_{{crit}}={b_crit:.3f}M$)',
    )
    ax4.axvline(
        r_h_val,
        color='black',
        linestyle=':',
        alpha=0.8,
        label=f'event horizon ($r={r_h_val:.3f}M$)',
    )
    ax4.set_title(
        f'Effective potential for photons: {metrics[choice]}', fontsize=12
    )
    ax4.set_xlabel('$r/M$')
    ax4.set_ylabel(r'$V_{\rm eff}\;(M^{-2})$')
    ax4.set_xlim(r_h_val, r_plot_max)
    ax4.set_ylim(0, 1.15 * float(np.max(V_arr)))
    ax4.legend(loc='upper right', framealpha=0.9)
    ax4.grid(True, alpha=0.3)
    ax4.tick_params(direction='in', top=True, right=True)
    fig4.tight_layout()
    save_fig(fig4, f'veff_{choice}')
    plt.show()
    plt.close(fig4)


    # ==========================================
    # SIMULATION 5: EFFECTIVE POTENTIAL COMPARED WITH SCHWARZSCHILD
    # ==========================================
    # The potential landscape of Simulation 4, drawn together with the
    # Schwarzschild reference (M = 1), plus the difference V - V_Schw and a
    # comparison table. Skipped for Schwarzschild itself (it is the reference).
    if choice == '1':
        print('Simulation 5 skipped: Schwarzschild is the reference metric.')
    else:
        r_h_S, r_ph_S = 2.0, 3.0  # Schwarzschild, M = 1
        b_crit_S = 3.0 * np.sqrt(3.0)
        V_peak_S = 1.0 / b_crit_S**2

        def V_schw(rr):
            return (1.0 - 2.0 / rr) / rr**2

        r_lo = 1.001 * min(r_h_val, r_h_S)
        r5 = np.linspace(r_lo, r_plot_max, 3000)
        with np.errstate(all='ignore'):
            # each curve only exists outside its own horizon
            V_this = np.where(r5 > r_h_val, f_r_func(r5) / r5**2, np.nan)
            V_S = np.where(r5 > r_h_S, V_schw(r5), np.nan)
        dV = V_this - V_S  # NaN wherever either curve is undefined

        d_rh = 100.0 * (r_h_val - r_h_S) / r_h_S
        d_rph = 100.0 * (r_ph_val - r_ph_S) / r_ph_S
        d_b = 100.0 * (b_crit - b_crit_S) / b_crit_S
        print('--- SIMULATION 5: comparison with Schwarzschild (M = 1) ---')
        print(f'  {"":<22}{"this metric":>14}{"Schwarzschild":>16}{"difference":>13}')
        print(f'  {"event horizon r_h":<22}{r_h_val:>14.6f}{r_h_S:>16.6f}{d_rh:>12.3f}%')
        print(f'  {"photon sphere r_ph":<22}{r_ph_val:>14.6f}{r_ph_S:>16.6f}{d_rph:>12.3f}%')
        print(f'  {"critical b_crit":<22}{b_crit:>14.6f}{b_crit_S:>16.6f}{d_b:>12.3f}%')
        print(f'  {"peak 1/b_crit^2":<22}{V_peak:>14.6f}{V_peak_S:>16.6f}'
              f'{100.0 * (V_peak - V_peak_S) / V_peak_S:>12.3f}%')
        print('\n')

        fig5, (ax5, ax5d) = plt.subplots(
            2, 1, figsize=(8, 7), sharex=True, facecolor='white',
            gridspec_kw={'height_ratios': [3, 1.3]},
        )
        ax5.plot(
            r5, V_this, color=COL['escaped'], linewidth=2,
            label=(f'{metrics[choice]}\n'
                   f'$r_h={r_h_val:.3f}M,\\ r_{{ph}}={r_ph_val:.3f}M,\\ '
                   f'b_{{crit}}={b_crit:.3f}M$'),
        )
        ax5.plot(
            r5, V_S, color='black', linewidth=1.6, linestyle='--',
            label=(f'Schwarzschild\n$r_h={r_h_S:.3f}M,\\ r_{{ph}}={r_ph_S:.3f}M,\\ '
                   f'b_{{crit}}={b_crit_S:.3f}M$'),
        )
        ax5.scatter([r_ph_val], [V_peak], color=COL['critical'], s=55, zorder=5)
        ax5.scatter([r_ph_S], [V_peak_S], color='black', s=45, zorder=5)
        for ax_x in (ax5, ax5d):
            ax_x.axvline(r_ph_val, color=COL['critical'], linestyle=':', alpha=0.8)
            ax_x.axvline(r_ph_S, color='gray', linestyle=':', alpha=0.9)
        ax5.axhline(V_peak, color=COL['critical'], linestyle=':', alpha=0.6)
        ax5.axhline(V_peak_S, color='gray', linestyle=':', alpha=0.8)
        ax5.set_title(f'Effective potential compared with Schwarzschild:\n{metrics[choice]}',
                      fontsize=12)
        ax5.set_ylabel(r'$V_{\rm eff}\;(M^{-2})$')
        ax5.set_ylim(0, 1.15 * max(float(np.nanmax(V_this)), float(np.nanmax(V_S))))
        ax5.legend(loc='upper right', framealpha=0.9, fontsize=8.5)
        ax5.grid(True, alpha=0.3)

        ax5d.plot(r5, dV, color=COL['critical'], linewidth=1.6)
        ax5d.axhline(0, color='black', linewidth=0.8)
        ax5d.set_xlabel('$r/M$')
        ax5d.set_ylabel(r'$V-V_{\rm Schw}$')
        ax5d.set_xlim(r_lo, r_plot_max)
        ax5d.grid(True, alpha=0.3)
        for ax_x in (ax5, ax5d):
            ax_x.tick_params(direction='in', top=True, right=True)
        fig5.tight_layout()
        save_fig(fig5, f'veff_vs_schwarzschild_{choice}')
        plt.show()
        plt.close(fig5)


if __name__ == '__main__':
    automated_black_hole_engine()
