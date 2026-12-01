"""Bound-constrained limited-memory BFGS (L-BFGS-B 3.0), pure Mojo.

The algorithm is a faithful port of the SciPy 1.18.1 C translation of
L-BFGS-B 3.0 (Byrd, Lu, Nocedal and Zhu 1995; Morales and Nocedal 2011) driven
the way `scipy.optimize.minimize(method="L-BFGS-B", jac=True)` drives it:
the start is clipped into the box, evaluations at an unchanged point are served
from a one-point cache, and the iteration / evaluation budgets are checked after
each accepted iterate. See docs/LBFGSB.md for the contract.
"""
from numojo import NDArray, Shape
from std.math import abs, inf, isfinite, isinf, max, min
from .contracts import Objective, Status
from ._lbfgsb_core import (
    EPSMACH,
    MoreThuente,
    SearchTask,
    active,
    cauchy,
    cmprlb,
    dnrm2,
    ddot,
    fmax,
    fmin,
    formk,
    formt,
    freev,
    matupd,
    projgr,
    subsm,
)


struct LBFGSBConfig(Copyable, Movable):
    """Options with SciPy `minimize(method="L-BFGS-B")` names and defaults.

    - history_size: maxcor, number of stored correction pairs (m).
    - max_iterations: maxiter, checked after every accepted iterate.
    - max_evaluations: maxfun; the run stops after an accepted iterate once the
      number of objective evaluations EXCEEDS this value (SciPy semantics).
    - function_tolerance: ftol; stop when (f_k - f_{k+1}) / max(|f_k|,
      |f_{k+1}|, 1) <= ftol (the reference's factr * epsmch).
    - projected_gradient_tolerance: gtol / pgtol on the projected gradient's
      infinity norm.
    - max_line_search_steps: maxls, trial steps per line search.
    - propagate_nonfinite: False (default) stops with Status.nonfinite on a
      NaN/infinite value or gradient and restores the last accepted point.
      True passes such values to the algorithm exactly like SciPy does, e.g.
      a +inf value that marks an infeasible trial step.
    """

    var history_size: Int
    var max_iterations: Int
    var max_evaluations: Int
    var function_tolerance: Float64
    var projected_gradient_tolerance: Float64
    var max_line_search_steps: Int
    var propagate_nonfinite: Bool

    def __init__(
        out self,
        history_size: Int = 10,
        max_iterations: Int = 15000,
        max_evaluations: Int = 15000,
        function_tolerance: Float64 = 2.2204460492503131e-09,
        projected_gradient_tolerance: Float64 = 1e-5,
        max_line_search_steps: Int = 20,
        propagate_nonfinite: Bool = False,
    ):
        self.history_size = history_size
        self.max_iterations = max_iterations
        self.max_evaluations = max_evaluations
        self.function_tolerance = function_tolerance
        self.projected_gradient_tolerance = projected_gradient_tolerance
        self.max_line_search_steps = max_line_search_steps
        self.propagate_nonfinite = propagate_nonfinite

    def validate(self) raises:
        """Raise a descriptive error for an invalid option."""
        if self.history_size <= 0:
            raise Error(
                "LBFGSBConfig: history_size must be positive, got ",
                self.history_size,
            )
        if self.max_iterations < 0 or self.max_evaluations < 0:
            raise Error(
                "LBFGSBConfig: max_iterations and max_evaluations must be"
                " nonnegative, got ",
                self.max_iterations,
                " and ",
                self.max_evaluations,
            )
        if not (
            isfinite(self.function_tolerance) and self.function_tolerance >= 0
        ):
            raise Error(
                "LBFGSBConfig: function_tolerance must be finite and"
                " nonnegative, got ",
                self.function_tolerance,
            )
        if not (
            isfinite(self.projected_gradient_tolerance)
            and self.projected_gradient_tolerance >= 0
        ):
            raise Error(
                "LBFGSBConfig: projected_gradient_tolerance must be finite and"
                " nonnegative, got ",
                self.projected_gradient_tolerance,
            )
        if self.max_line_search_steps <= 0:
            raise Error(
                "LBFGSBConfig: max_line_search_steps must be positive, got ",
                self.max_line_search_steps,
            )


struct LBFGSBState[dtype: DType](Movable):
    """Final or current iterate as SciPy's OptimizeResult reports it.

    x, gradient and value are the point SciPy returns: the last accepted
    iterate, or the start after an abnormal line search. `iterations` is
    SciPy's `nit` and `evaluations` its `nfev` (= `njev`).
    """

    var x: NDArray[Self.dtype]
    var gradient: NDArray[Self.dtype]
    var value: SIMD[Self.dtype, 1]
    var has_accepted: Bool
    var iterations: Int
    var evaluations: Int
    var status: Int
    var task_message: Int
    var error_message: String

    def __init__(out self, n: Int) raises:
        self.x = NDArray[Self.dtype](Shape(n))
        self.gradient = NDArray[Self.dtype](Shape(n))
        self.value = 0
        self.has_accepted = False
        self.iterations = 0
        self.evaluations = 0
        self.status = Status.ready
        self.task_message = 0
        self.error_message = ""


struct LBFGSB[dtype: DType](Movable):
    """Reusable L-BFGS-B workspace for problems of dimension n.

    Call `minimize(objective, initial, lower, upper)`; results are in `state`.
    Workspace is allocated once and reused by every call on this solver.
    """

    var n: Int
    var m: Int
    var config: LBFGSBConfig
    var state: LBFGSBState[Self.dtype]
    # Problem data (Float64 working copies).
    var _l: List[Float64]
    var _u: List[Float64]
    var _nbd: List[Int]
    var _x: List[Float64]
    var _g: List[Float64]
    var _f: Float64
    # Reference workspace (see setulb's partition of wa / iwa).
    var _ws: List[Float64]
    var _wy: List[Float64]
    var _sy: List[Float64]
    var _ss: List[Float64]
    var _wt: List[Float64]
    var _wn: List[Float64]
    var _snd: List[Float64]
    var _z: List[Float64]
    var _r: List[Float64]
    var _d: List[Float64]
    var _t: List[Float64]
    var _xp: List[Float64]
    var _wa_p: List[Float64]
    var _wa_c: List[Float64]
    var _wa_wbp: List[Float64]
    var _wa_v: List[Float64]
    var _scratch: List[Float64]
    var _index: List[Int]
    var _iwhere: List[Int]
    var _indx2: List[Int]
    # Evaluation cache of SciPy's ScalarFunction (last evaluated point).
    var _cache_x: List[Float64]
    var _cache_g: List[Float64]
    var _cache_f: Float64
    var _cache_valid: Bool
    var _call_x: NDArray[Self.dtype]
    var _call_g: NDArray[Self.dtype]
    # Diagnostics of the last run.
    var bfgs_updates: Int
    var skipped_updates: Int
    var restarts: Int
    var cauchy_segments: Int
    var line_search_steps: Int
    var free_variables: Int
    var active_constraints: Int
    var projected_gradient_norm: Float64
    var projected_start: Bool
    var last_step: Float64
    var direction_norm: Float64
    var directional_derivative: Float64
    var line_search_info: Int
    var subspace_word: Int
    var all_fixed: Bool
    var scipy_result_value: Float64

    def __init__(
        out self, n: Int, var config: LBFGSBConfig = LBFGSBConfig()
    ) raises:
        comptime assert (
            Self.dtype == DType.float32 or Self.dtype == DType.float64
        ), "LBFGSB supports float32 and float64"
        if n <= 0:
            raise Error(
                "LBFGSB: dimension must be positive (SciPy reports ERROR: N"
                " .LE. 0), got ",
                n,
            )
        config.validate()
        var m = config.history_size
        if n > Int.MAX // (4 * m):
            raise Error("LBFGSB: workspace size overflow for n=", n, " m=", m)
        self.n = n
        self.m = m
        self.config = config^
        self.state = LBFGSBState[Self.dtype](n)
        self._l = List[Float64](length=n, fill=0.0)
        self._u = List[Float64](length=n, fill=0.0)
        self._nbd = List[Int](length=n, fill=0)
        self._x = List[Float64](length=n, fill=0.0)
        self._g = List[Float64](length=n, fill=0.0)
        self._f = 0
        self._ws = List[Float64](length=m * n, fill=0.0)
        self._wy = List[Float64](length=m * n, fill=0.0)
        self._sy = List[Float64](length=m * m, fill=0.0)
        self._ss = List[Float64](length=m * m, fill=0.0)
        self._wt = List[Float64](length=m * m, fill=0.0)
        self._wn = List[Float64](length=4 * m * m, fill=0.0)
        self._snd = List[Float64](length=4 * m * m, fill=0.0)
        self._z = List[Float64](length=n, fill=0.0)
        self._r = List[Float64](length=n, fill=0.0)
        self._d = List[Float64](length=n, fill=0.0)
        self._t = List[Float64](length=n, fill=0.0)
        self._xp = List[Float64](length=n, fill=0.0)
        self._wa_p = List[Float64](length=2 * m, fill=0.0)
        self._wa_c = List[Float64](length=2 * m, fill=0.0)
        self._wa_wbp = List[Float64](length=2 * m, fill=0.0)
        self._wa_v = List[Float64](length=2 * m, fill=0.0)
        self._scratch = List[Float64](length=2 * m, fill=0.0)
        self._index = List[Int](length=n, fill=0)
        self._iwhere = List[Int](length=n, fill=0)
        self._indx2 = List[Int](length=n, fill=0)
        self._cache_x = List[Float64](length=n, fill=0.0)
        self._cache_g = List[Float64](length=n, fill=0.0)
        self._cache_f = 0
        self._cache_valid = False
        self._call_x = NDArray[Self.dtype](Shape(n))
        self._call_g = NDArray[Self.dtype](Shape(n))
        self.bfgs_updates = 0
        self.skipped_updates = 0
        self.restarts = 0
        self.cauchy_segments = 0
        self.line_search_steps = 0
        self.free_variables = n
        self.active_constraints = 0
        self.projected_gradient_norm = 0
        self.projected_start = False
        self.last_step = 0
        self.direction_norm = 0
        self.directional_derivative = 0
        self.line_search_info = 0
        self.subspace_word = -1
        self.all_fixed = False
        self.scipy_result_value = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def converged(self) -> Bool:
        """True when the last run met the gradient or function criterion."""
        return (
            self.state.status == Status.converged_gradient
            or self.state.status == Status.converged_function
        )

    def scipy_warnflag(self) -> Int:
        """SciPy OptimizeResult.status: 0 converged, 1 budget, 2 other."""
        if self.converged():
            return 0
        if (
            self.state.status == Status.iteration_limit
            or self.state.status == Status.evaluation_limit
        ):
            return 1
        return 2

    def message(self) -> String:
        """SciPy-style termination message of the last run."""
        var status = self.state.status
        if status == Status.converged_gradient and self.all_fixed:
            return "All independent variables were fixed by bounds."
        if status == Status.converged_gradient:
            return "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL"
        if status == Status.converged_function:
            return "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH"
        if status == Status.iteration_limit:
            return "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"
        if status == Status.evaluation_limit:
            return "STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT"
        if status == Status.line_search_failed:
            return "ABNORMAL: "
        if status == Status.callback_error:
            return "CALLBACK ERROR: " + self.state.error_message
        if status == Status.nonfinite:
            return "NONFINITE: " + self.state.error_message
        if status == Status.ready:
            return "READY"
        return "STATUS " + String(status)

    def minimize[
        O: Objective
    ](
        mut self,
        mut objective: O,
        initial: NDArray[Self.dtype],
        lower: NDArray[Self.dtype],
        upper: NDArray[Self.dtype],
    ) raises -> Int:
        """Minimize objective over lower <= x <= upper; return the status.

        Raises on invalid shapes, nonfinite start, NaN bounds or lower >
        upper. Objective failures are reported through the returned status.
        """
        comptime assert O.dtype == Self.dtype, "objective dtype must match"
        self._load_problem(initial, lower, upper)
        self._reset_run()
        if self._all_fixed():
            # scipy.optimize.minimize returns without calling L-BFGS-B: one
            # evaluation at the bounds, nit = 0, success.
            if not self._evaluate(objective):
                return self.state.status
            self.projected_gradient_norm = 0
            self.all_fixed = True
            self._finish(Status.converged_gradient, 0)
            self.state.has_accepted = True
            return self.state.status
        # SciPy's ScalarFunction evaluates the clipped start at construction.
        if not self._evaluate(objective):
            return self.state.status
        self._publish(True)
        self._mainlb(objective)
        return self.state.status

    def _all_fixed(self) -> Bool:
        for i in range(self.n):
            if self._nbd[i] != 2 or self._l[i] != self._u[i]:
                return False
        return True

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _load_problem(
        mut self,
        initial: NDArray[Self.dtype],
        lower: NDArray[Self.dtype],
        upper: NDArray[Self.dtype],
    ) raises:
        var n = self.n
        if initial.ndim != 1 or initial.size != n:
            raise Error(
                "LBFGSB.minimize: initial must be rank-1 with ", n, " entries"
            )
        if lower.ndim != 1 or lower.size != n or upper.ndim != 1 or upper.size != n:
            raise Error(
                "LBFGSB.minimize: lower and upper must be rank-1 with ",
                n,
                " entries",
            )
        for i in range(n):
            var x0 = Float64(
                initial.unsafe_ptr()[unsafe_offset=i * initial.strides._buf.ptr[]]
            )
            var lo = Float64(
                lower.unsafe_ptr()[unsafe_offset=i * lower.strides._buf.ptr[]]
            )
            var hi = Float64(
                upper.unsafe_ptr()[unsafe_offset=i * upper.strides._buf.ptr[]]
            )
            if not isfinite(x0):
                raise Error(
                    "LBFGSB.minimize: initial[", i, "] is not finite: ", x0
                )
            if lo != lo or hi != hi:
                raise Error("LBFGSB.minimize: bound ", i, " is NaN")
            if lo > hi:
                raise Error(
                    "LBFGSB - one of the lower bounds is greater than an upper"
                    " bound: lower[",
                    i,
                    "]=",
                    lo,
                    " > upper[",
                    i,
                    "]=",
                    hi,
                )
            if lo == inf[DType.float64]() or hi == -inf[DType.float64]():
                raise Error(
                    "LBFGSB.minimize: bound ", i, " excludes every finite point"
                )
            # np.clip(x0, lower, upper) before any evaluation.
            self._x[i] = min(max(x0, lo), hi)
            var has_lower = not isinf(lo)
            var has_upper = not isinf(hi)
            self._l[i] = lo if has_lower else 0.0
            self._u[i] = hi if has_upper else 0.0
            if has_lower and has_upper:
                self._nbd[i] = 2
            elif has_lower:
                self._nbd[i] = 1
            elif has_upper:
                self._nbd[i] = 3
            else:
                self._nbd[i] = 0

    def _reset_run(mut self):
        self.state.has_accepted = False
        self.state.iterations = 0
        self.state.evaluations = 0
        self.state.status = Status.ready
        self.state.task_message = 0
        self.state.error_message = ""
        self._cache_valid = False
        self.bfgs_updates = 0
        self.skipped_updates = 0
        self.restarts = 0
        self.cauchy_segments = 0
        self.line_search_steps = 0
        self.free_variables = self.n
        self.active_constraints = 0
        self.projected_gradient_norm = 0
        self.projected_start = False
        self.last_step = 0
        self.direction_norm = 0
        self.directional_derivative = 0
        self.line_search_info = 0
        self.subspace_word = -1
        self.all_fixed = False
        self.scipy_result_value = 0

    # ------------------------------------------------------------------
    # Objective boundary (SciPy ScalarFunction semantics)
    # ------------------------------------------------------------------

    def _evaluate[O: Objective](mut self, mut objective: O) -> Bool:
        """Evaluate at self._x into _f/_g; reuse the cache for an equal point.
        """
        var n = self.n
        if self._cache_valid:
            var same = True
            for i in range(n):
                if self._cache_x[i] != self._x[i]:
                    same = False
                    break
            if same:
                self._f = self._cache_f
                self.scipy_result_value = self._cache_f
                for i in range(n):
                    self._g[i] = self._cache_g[i]
                return True
        var px = self._call_x.unsafe_ptr()
        var pg = self._call_g.unsafe_ptr()
        for i in range(n):
            px[unsafe_offset=i] = self._x[i].cast[Self.dtype]()
            pg[unsafe_offset=i] = Scalar[Self.dtype](0)
        self.state.evaluations += 1
        var value: Float64
        try:
            value = Float64(
                objective.evaluate(
                    rebind[NDArray[O.dtype]](self._call_x),
                    rebind[NDArray[O.dtype]](self._call_g),
                )
            )
        except err:
            self.state.error_message = String(err)
            self.state.status = Status.callback_error
            return False
        var finite = isfinite(value)
        for i in range(n):
            var gi = Float64(pg[unsafe_offset=i])
            if not isfinite(gi):
                finite = False
            self._g[i] = gi
        self._f = value
        self.scipy_result_value = value
        if not finite and not self.config.propagate_nonfinite:
            self.state.error_message = (
                "objective returned a nonfinite value or gradient at evaluation "
                + String(self.state.evaluations)
            )
            self.state.status = Status.nonfinite
            return False
        for i in range(n):
            self._cache_x[i] = self._x[i]
            self._cache_g[i] = self._g[i]
        self._cache_f = value
        self._cache_valid = True
        return True

    def _publish(mut self, accepted: Bool):
        var px = self.state.x.unsafe_ptr()
        var pg = self.state.gradient.unsafe_ptr()
        for i in range(self.n):
            px[unsafe_offset=i] = self._x[i].cast[Self.dtype]()
            pg[unsafe_offset=i] = self._g[i].cast[Self.dtype]()
        self.state.value = self._f.cast[Self.dtype]()
        if accepted:
            self.state.has_accepted = True

    def _restore_start(mut self, fold: Float64):
        """Reference failure path: x = t, g = r, f = fold."""
        for i in range(self.n):
            self._x[i] = self._t[i]
            self._g[i] = self._r[i]
        self._f = fold

    def _finish(mut self, status: Int, message: Int):
        self.state.status = status
        self.state.task_message = message
        self._publish(False)

    # ------------------------------------------------------------------
    # mainlb driver (reverse communication unrolled into direct calls)
    # ------------------------------------------------------------------

    def _mainlb[O: Objective](mut self, mut objective: O):
        var n = self.n
        var m = self.m
        var maxls = self.config.max_line_search_steps
        var pgtol = self.config.projected_gradient_tolerance
        # factr = ftol / eps; tol = factr * epsmach, exactly as the wrapper.
        var factr = self.config.function_tolerance / EPSMACH
        var tol = factr * EPSMACH
        var col = 0
        var head = 0
        var theta = Float64(1)
        var iupdat = 0
        var updatd = False
        var iback = 0
        var itail = 0
        var iword: Int
        var nfree = n
        var nenter = 0
        var ileave = 0
        var fold = Float64(0)
        var dnorm = Float64(0)
        var gd: Float64
        var gdold = Float64(0)
        var stp = Float64(0)
        var dtd = Float64(0)
        var stpmx = Float64(0)
        var iter = 0
        var nseg = 0
        var ifun = 0
        var info = 0
        var flags = active(n, self._l, self._u, self._nbd, self._x, self._iwhere)
        self.projected_start = flags.projected
        var cnstnd = flags.constrained
        var boxed = flags.boxed
        var search = MoreThuente()
        # FG_START: the wrapper's cache returns the initial evaluation.
        var sbgnrm = projgr(n, self._l, self._u, self._nbd, self._x, self._g)
        self.projected_gradient_norm = sbgnrm
        if sbgnrm <= pgtol:
            self._finish(Status.converged_gradient, 401)
            return
        while True:
            iword = -1
            var wrk: Bool
            if cnstnd or col == 0:
                info = cauchy(
                    n, self._x, self._l, self._u, self._nbd, self._g,
                    self._indx2, self._iwhere, self._t, self._d, self._z,
                    m, self._wy, self._ws, self._sy, self._wt, theta, col,
                    head, self._wa_p, self._wa_c, self._wa_wbp, self._wa_v,
                    nseg, sbgnrm,
                )
                if info != 0:
                    info = 0
                    col = 0
                    head = 0
                    theta = 1.0
                    iupdat = 0
                    updatd = False
                    self.restarts += 1
                    continue
                self.cauchy_segments += nseg
                var change = freev(
                    n, nfree, self._index, self._indx2, self._iwhere, updatd,
                    cnstnd, iter,
                )
                nfree = change.nfree
                nenter = change.nenter
                ileave = change.ileave
                wrk = change.wrk
            else:
                for i in range(n):
                    self._z[i] = self._x[i]
                wrk = updatd
                nseg = 0
            self.free_variables = nfree
            self.active_constraints = n - nfree
            if nfree != 0 and col != 0:
                if wrk:
                    info = formk(
                        n, nfree, self._index, nenter, ileave, self._indx2,
                        iupdat, updatd, self._wn, self._snd, m, self._ws,
                        self._wy, self._sy, theta, col, head, self._scratch,
                    )
                if info != 0:
                    info = 0
                    col = 0
                    head = 0
                    theta = 1.0
                    iupdat = 0
                    updatd = False
                    self.restarts += 1
                    continue
                info = cmprlb(
                    n, m, self._x, self._g, self._ws, self._wy, self._sy,
                    self._wt, self._z, self._r, self._wa_c, self._wa_p,
                    self._index, theta, col, head, nfree, cnstnd,
                )
                if info == 0:
                    info = subsm(
                        n, m, nfree, self._index, self._l, self._u, self._nbd,
                        self._z, self._r, self._xp, self._ws, self._wy, theta,
                        self._x, self._g, col, head, iword, self._wa_p,
                        self._wn,
                    )
                if info != 0:
                    info = 0
                    col = 0
                    head = 0
                    theta = 1.0
                    iupdat = 0
                    updatd = False
                    self.restarts += 1
                    continue
            for i in range(n):
                self._d[i] = self._z[i] - self._x[i]
            # --- line search (lnsrlb / dcsrch reverse communication) ---
            var in_search = False
            var restart = False
            while True:
                var request_fg: Bool
                if not in_search:
                    dnorm = dnrm2(n, self._d)
                    dtd = dnorm * dnorm
                    stpmx = 1.0e10
                    if cnstnd:
                        if iter == 0:
                            stpmx = 1.0
                        else:
                            for i in range(n):
                                var a1 = self._d[i]
                                if self._nbd[i] != 0:
                                    if a1 < 0.0 and self._nbd[i] <= 2:
                                        var a2 = self._l[i] - self._x[i]
                                        if a2 >= 0.0:
                                            stpmx = 0.0
                                        elif a1 * stpmx < a2:
                                            stpmx = a2 / a1
                                    elif a1 > 0.0 and self._nbd[i] >= 2:
                                        var a2 = self._u[i] - self._x[i]
                                        if a2 <= 0.0:
                                            stpmx = 0.0
                                        elif a1 * stpmx > a2:
                                            stpmx = a2 / a1
                    if iter == 0 and not boxed:
                        stp = fmin(1.0 / dnorm, stpmx)
                    else:
                        stp = 1.0
                    for i in range(n):
                        self._t[i] = self._x[i]
                        self._r[i] = self._g[i]
                    fold = self._f
                    ifun = 0
                    iback = 0
                    search.task = SearchTask.start
                    search.message = 0
                gd = ddot(n, self._g, 0, self._d, 0)
                request_fg = False
                var descent_failed = False
                if ifun == 0:
                    gdold = gd
                    if gd >= 0.0:
                        info = -4
                        descent_failed = True
                if not descent_failed:
                    search.search(self._f, gd, stp, 1e-3, 0.9, 0.1, 0.0, stpmx)
                    if (
                        search.task != SearchTask.convergence
                        and search.task != SearchTask.warning
                    ):
                        request_fg = True
                        in_search = True
                        ifun += 1
                        iback = ifun - 1
                        if stp == 1.0:
                            for i in range(n):
                                self._x[i] = self._z[i]
                        else:
                            for i in range(n):
                                var xi = stp * self._d[i] + self._t[i]
                                if self._nbd[i] == 1 or self._nbd[i] == 2:
                                    xi = fmax(xi, self._l[i])
                                if self._nbd[i] == 2 or self._nbd[i] == 3:
                                    xi = fmin(xi, self._u[i])
                                self._x[i] = xi
                self.line_search_steps = ifun
                if info != 0 or iback >= maxls:
                    self._restore_start(fold)
                    if col == 0:
                        if info == 0:
                            info = -9
                            ifun -= 1
                            iback -= 1
                        iter += 1
                        self.line_search_steps = ifun
                        self.line_search_info = info
                        self._finish(Status.line_search_failed, 0)
                        return
                    info = 0
                    col = 0
                    head = 0
                    theta = 1.0
                    iupdat = 0
                    updatd = False
                    self.restarts += 1
                    restart = True
                    break
                if request_fg:
                    if not self._evaluate(objective):
                        # Keep the last accepted iterate on callback failure.
                        var status = self.state.status
                        self._restore_start(fold)
                        self._finish(status, 0)
                        return
                    continue
                break
            if restart:
                continue
            iter += 1
            self.last_step = stp
            self.direction_norm = dnorm
            self.directional_derivative = gd
            self.subspace_word = iword
            sbgnrm = projgr(n, self._l, self._u, self._nbd, self._x, self._g)
            self.projected_gradient_norm = sbgnrm
            # --- NEW_X: SciPy wrapper budget checks ---
            self.state.iterations += 1
            self._publish(True)
            if self.state.iterations >= self.config.max_iterations:
                self._finish(Status.iteration_limit, 504)
                return
            if self.state.evaluations > self.config.max_evaluations:
                self._finish(Status.evaluation_limit, 502)
                return
            # --- LINE777: convergence tests and limited-memory update ---
            if sbgnrm <= pgtol:
                self._finish(Status.converged_gradient, 401)
                return
            var ddum = fmax(fmax(abs(fold), abs(self._f)), 1.0)
            if (fold - self._f) <= tol * ddum:
                self._finish(Status.converged_function, 402)
                return
            for i in range(n):
                self._r[i] = self._g[i] - self._r[i]
            var rnorm = dnrm2(n, self._r)
            var rr = rnorm * rnorm
            var dr: Float64
            if stp == 1.0:
                dr = gd - gdold
                ddum = -gdold
            else:
                dr = (gd - gdold) * stp
                for i in range(n):
                    self._d[i] = stp * self._d[i]
                ddum = -gdold * stp
            if dr <= EPSMACH * ddum:
                self.skipped_updates += 1
                updatd = False
                continue
            updatd = True
            iupdat += 1
            self.bfgs_updates += 1
            matupd(
                n, m, self._ws, self._wy, self._sy, self._ss, self._d, self._r,
                itail, iupdat, col, head, theta, rr, dr, stp, dtd,
            )
            info = formt(m, self._wt, self._sy, self._ss, col, theta)
            if info != 0:
                info = 0
                col = 0
                head = 0
                theta = 1.0
                iupdat = 0
                updatd = False
                self.restarts += 1
                continue
