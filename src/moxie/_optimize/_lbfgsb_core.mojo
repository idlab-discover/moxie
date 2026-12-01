"""Internal L-BFGS-B kernels: a line-by-line port of SciPy 1.18.1 lbfgsb.c.

Every routine keeps the reference's 0-based index arithmetic, storage layout
(column-major n*m secant matrices, m*m and 2m*2m middle matrices) and operation
order so that trajectories can be compared with the compiled reference.  BLAS
and LAPACK calls of the reference are replaced by the reference-BLAS loop order
(dot products ascending, triangular back substitution descending, unblocked
Cholesky with reciprocal scaling). Workspace is Float64 for every problem dtype.
"""
from std.math import abs, sqrt


comptime EPSMACH: Float64 = 2.220446049250313e-016


@always_inline
def fmax(a: Float64, b: Float64) -> Float64:
    """C99 fmax: a NaN argument yields the other argument."""
    if a != a:
        return b
    if b != b:
        return a
    return a if a > b else b


@always_inline
def fmin(a: Float64, b: Float64) -> Float64:
    """C99 fmin: a NaN argument yields the other argument."""
    if a != a:
        return b
    if b != b:
        return a
    return a if a < b else b


def ddot(
    n: Int, x: List[Float64], x_off: Int, y: List[Float64], y_off: Int
) -> Float64:
    var total = Float64(0)
    for i in range(n):
        total += x[x_off + i] * y[y_off + i]
    return total


def dnrm2(n: Int, x: List[Float64]) -> Float64:
    var total = Float64(0)
    for i in range(n):
        total += x[i] * x[i]
    return sqrt(total)


def potrf_upper(mut a: List[Float64], off: Int, lda: Int, n: Int) -> Int:
    """Unblocked upper Cholesky A = U^T U in place (LAPACK dpotf2 order).

    Returns 0 on success or the 1-based index of the failed pivot.
    """
    for j in range(n):
        var ajj = a[off + j + lda * j]
        for k in range(j):
            ajj -= a[off + k + lda * j] * a[off + k + lda * j]
        if ajj <= 0 or ajj != ajj:
            a[off + j + lda * j] = ajj
            return j + 1
        ajj = sqrt(ajj)
        a[off + j + lda * j] = ajj
        var scale = 1.0 / ajj
        for i in range(j + 1, n):
            var value = a[off + j + lda * i]
            for k in range(j):
                value -= a[off + k + lda * j] * a[off + k + lda * i]
            a[off + j + lda * i] = value * scale
    return 0


def trsv_upper(
    a: List[Float64],
    a_off: Int,
    lda: Int,
    n: Int,
    mut b: List[Float64],
    b_off: Int,
    transpose: Bool,
) -> Int:
    """Solve U^T x = b (transpose) or U x = b in place (LAPACK dtrtrs).

    Returns the 1-based index of an exactly zero diagonal, else 0.
    """
    for i in range(n):
        if a[a_off + i + lda * i] == 0:
            return i + 1
    if transpose:
        for i in range(n):
            var value = b[b_off + i]
            for k in range(i):
                value -= a[a_off + k + lda * i] * b[b_off + k]
            b[b_off + i] = value / a[a_off + i + lda * i]
    else:
        for ii in range(n):
            var i = n - 1 - ii
            var value = b[b_off + i]
            for kk in range(n - 1 - i):
                var k = n - 1 - kk
                value -= a[a_off + i + lda * k] * b[b_off + k]
            b[b_off + i] = value / a[a_off + i + lda * i]
    return 0


def projgr(
    n: Int,
    l: List[Float64],
    u: List[Float64],
    nbd: List[Int],
    x: List[Float64],
    g: List[Float64],
) -> Float64:
    """Infinity norm of the projected gradient (NaN propagates as in SciPy)."""
    var sbgnrm = Float64(0)
    for i in range(n):
        var gi = g[i]
        if gi != gi:
            return gi
        if nbd[i] != 0:
            if gi < 0.0:
                if nbd[i] >= 2:
                    gi = fmax(x[i] - u[i], gi)
            else:
                if nbd[i] <= 2:
                    gi = fmin(x[i] - l[i], gi)
        sbgnrm = fmax(sbgnrm, abs(gi))
    return sbgnrm


@fieldwise_init
struct ActiveFlags(Copyable, Movable):
    var projected: Bool
    var constrained: Bool
    var boxed: Bool


def active(
    n: Int,
    l: List[Float64],
    u: List[Float64],
    nbd: List[Int],
    mut x: List[Float64],
    mut iwhere: List[Int],
) -> ActiveFlags:
    var flags = ActiveFlags(False, False, True)
    for i in range(n):
        if nbd[i] > 0:
            if nbd[i] <= 2 and x[i] <= l[i]:
                if x[i] < l[i]:
                    flags.projected = True
                    x[i] = l[i]
            elif nbd[i] >= 2 and x[i] >= u[i]:
                if x[i] > u[i]:
                    flags.projected = True
                    x[i] = u[i]
    for i in range(n):
        if nbd[i] != 2:
            flags.boxed = False
        if nbd[i] == 0:
            iwhere[i] = -1
        else:
            flags.constrained = True
            if nbd[i] == 2 and u[i] - l[i] <= 0.0:
                iwhere[i] = 3
            else:
                iwhere[i] = 0
    return flags^


def bmv(
    m: Int,
    sy: List[Float64],
    wt: List[Float64],
    col: Int,
    v: List[Float64],
    mut p: List[Float64],
) -> Int:
    """Product of the 2m x 2m middle matrix with v (compact L-BFGS form)."""
    if col == 0:
        return 0
    p[col] = v[col]
    for i in range(1, col):
        var i2 = col + i
        var ssum = Float64(0)
        for k in range(i):
            ssum = ssum + sy[i + m * k] * v[k] / sy[k + m * k]
        p[i2] = v[i2] + ssum
    var info = trsv_upper(wt, 0, m, col, p, col, True)
    if info != 0:
        return info
    for i in range(col):
        p[i] = v[i] / sqrt(sy[i + m * i])
    info = trsv_upper(wt, 0, m, col, p, col, False)
    if info != 0:
        return info
    for i in range(col):
        p[i] = -p[i] / sqrt(sy[i + m * i])
    for i in range(col):
        var ssum = Float64(0)
        for k in range(i + 1, col):
            ssum = ssum + sy[k + m * i] * p[col + k] / sy[i + m * i]
        p[i] = p[i] + ssum
    return 0


def hpsolb(n: Int, mut t: List[Float64], mut iorder: List[Int], iheap: Int):
    """Heap-sort step selecting the next breakpoint (1-based reference logic)."""
    var i: Int
    var j: Int
    var ddum: Float64
    var indxin: Int
    if iheap == 0:
        for k in range(2, n + 2):
            ddum = t[k - 1]
            indxin = iorder[k - 1]
            i = k
            while i > 1:
                j = i // 2
                if ddum < t[j - 1]:
                    t[i - 1] = t[j - 1]
                    iorder[i - 1] = iorder[j - 1]
                    i = j
                else:
                    break
            t[i - 1] = ddum
            iorder[i - 1] = indxin
    if n > 0:
        i = 1
        var out = t[0]
        var indxout = iorder[0]
        ddum = t[n]
        indxin = iorder[n]
        while True:
            j = i + i
            if j <= n:
                if t[j] < t[j - 1]:
                    j += 1
                if t[j - 1] < ddum:
                    t[i - 1] = t[j - 1]
                    iorder[i - 1] = iorder[j - 1]
                    i = j
                else:
                    break
            else:
                break
        t[i - 1] = ddum
        iorder[i - 1] = indxin
        t[n] = out
        iorder[n] = indxout


def cauchy(
    n: Int,
    x: List[Float64],
    l: List[Float64],
    u: List[Float64],
    nbd: List[Int],
    g: List[Float64],
    mut iorder: List[Int],
    mut iwhere: List[Int],
    mut t: List[Float64],
    mut d: List[Float64],
    mut xcp: List[Float64],
    m: Int,
    wy: List[Float64],
    ws: List[Float64],
    sy: List[Float64],
    wt: List[Float64],
    theta: Float64,
    col: Int,
    head: Int,
    mut p: List[Float64],
    mut c: List[Float64],
    mut wbp: List[Float64],
    mut v: List[Float64],
    mut nseg: Int,
    sbgnrm: Float64,
) -> Int:
    """Generalized Cauchy point along the projected steepest-descent path."""
    var f1 = Float64(0)
    var tl = Float64(0)
    var tu = Float64(0)
    if sbgnrm <= 0.0:
        for i in range(n):
            xcp[i] = x[i]
        return 0
    var bnded = True
    var nfree = n
    var nbreak = -1
    var ibkmin = 0
    var bkmin = Float64(0)
    var col2 = 2 * col
    for i in range(col2):
        p[i] = 0.0
    for i in range(n):
        var neggi = -g[i]
        if iwhere[i] != 3 and iwhere[i] != -1:
            if nbd[i] <= 2:
                tl = x[i] - l[i]
            if nbd[i] >= 2:
                tu = u[i] - x[i]
            var xlower = nbd[i] <= 2 and tl <= 0.0
            var xupper = nbd[i] >= 2 and tu <= 0.0
            iwhere[i] = 0
            if xlower:
                if neggi <= 0.0:
                    iwhere[i] = 1
            elif xupper:
                if neggi >= 0.0:
                    iwhere[i] = 2
            else:
                if abs(neggi) <= 0.0:
                    iwhere[i] = -3
        var pointr = head
        if iwhere[i] != 0 and iwhere[i] != -1:
            d[i] = 0.0
        else:
            d[i] = neggi
            f1 = f1 - neggi * neggi
            for j in range(col):
                p[j] = p[j] + wy[i + n * pointr] * neggi
                p[col + j] = p[col + j] + ws[i + n * pointr] * neggi
                pointr = (pointr + 1) % m
            if nbd[i] <= 2 and nbd[i] != 0 and neggi < 0.0:
                nbreak += 1
                iorder[nbreak] = i
                t[nbreak] = tl / (-neggi)
                if nbreak == 0 or t[nbreak] < bkmin:
                    bkmin = t[nbreak]
                    ibkmin = nbreak
            elif nbd[i] >= 2 and neggi > 0.0:
                nbreak += 1
                iorder[nbreak] = i
                t[nbreak] = tu / neggi
                if nbreak == 0 or t[nbreak] < bkmin:
                    bkmin = t[nbreak]
                    ibkmin = nbreak
            else:
                nfree -= 1
                iorder[nfree] = i
                if abs(neggi) > 0.0:
                    bnded = False
    if theta != 1.0:
        for j in range(col):
            p[col + j] = theta * p[col + j]
    for i in range(n):
        xcp[i] = x[i]
    if nbreak == -1 and nfree == n:
        return 0
    for j in range(col2):
        c[j] = 0.0
    var f2 = -theta * f1
    var f2_org = f2
    if col > 0:
        var info = bmv(m, sy, wt, col, p, v)
        if info != 0:
            return info
        f2 = f2 - ddot(col2, v, 0, p, 0)
    var dtm = -f1 / f2
    var tsum = Float64(0)
    nseg = 1
    var nleft = nbreak
    var iter = 0
    var tj = Float64(0)
    var ibp: Int
    while nbreak > -1:
        var tj0 = tj
        if iter == 0:
            tj = bkmin
            ibp = iorder[ibkmin]
        else:
            if iter == 1:
                if ibkmin != nbreak:
                    t[ibkmin] = t[nbreak]
                    iorder[ibkmin] = iorder[nbreak]
            hpsolb(nleft, t, iorder, iter - 1)
            tj = t[nleft]
            ibp = iorder[nleft]
        var dt = tj - tj0
        if dtm < dt:
            if dtm <= 0.0:
                dtm = 0.0
            tsum = tsum + dtm
            for i in range(n):
                xcp[i] = xcp[i] + tsum * d[i]
            if col > 0:
                for j in range(col2):
                    c[j] = c[j] + dtm * p[j]
            return 0
        tsum = tsum + dt
        nleft -= 1
        iter += 1
        var dibp = d[ibp]
        d[ibp] = 0.0
        var zibp: Float64
        if dibp > 0.0:
            zibp = u[ibp] - x[ibp]
            xcp[ibp] = u[ibp]
            iwhere[ibp] = 2
        else:
            zibp = l[ibp] - x[ibp]
            xcp[ibp] = l[ibp]
            iwhere[ibp] = 1
        if nleft == -1 and nbreak == n:
            dtm = dt
            if col > 0:
                for j in range(col2):
                    c[j] = c[j] + dtm * p[j]
            return 0
        nseg += 1
        var dibp2 = dibp * dibp
        f1 = f1 + dt * f2 + dibp2 - theta * dibp * zibp
        f2 = f2 - theta * dibp2
        if col > 0:
            for j in range(col2):
                c[j] = c[j] + dt * p[j]
            var pointr = head
            for j in range(col):
                wbp[j] = wy[ibp + n * pointr]
                wbp[col + j] = theta * ws[ibp + n * pointr]
                pointr = (pointr + 1) % m
            var info = bmv(m, sy, wt, col, wbp, v)
            if info != 0:
                return info
            var wmc = ddot(col2, c, 0, v, 0)
            var wmp = ddot(col2, p, 0, v, 0)
            var wmw = ddot(col2, wbp, 0, v, 0)
            var negative = -dibp
            for j in range(col2):
                p[j] = p[j] + negative * wbp[j]
            f1 = f1 + dibp * wmc
            f2 = f2 + dibp * 2.0 * wmp - dibp2 * wmw
        f2 = fmax(EPSMACH * f2_org, f2)
        if nleft >= 0:
            dtm = -f1 / f2
        elif bnded:
            dtm = 0.0
            break
        else:
            dtm = -f1 / f2
            break
    if dtm <= 0.0:
        dtm = 0.0
    tsum = tsum + dtm
    for i in range(n):
        xcp[i] = xcp[i] + tsum * d[i]
    if col > 0:
        for j in range(col2):
            c[j] = c[j] + dtm * p[j]
    return 0


def cmprlb(
    n: Int,
    m: Int,
    x: List[Float64],
    g: List[Float64],
    ws: List[Float64],
    wy: List[Float64],
    sy: List[Float64],
    wt: List[Float64],
    z: List[Float64],
    mut r: List[Float64],
    c: List[Float64],
    mut wa: List[Float64],
    index: List[Int],
    theta: Float64,
    col: Int,
    head: Int,
    nfree: Int,
    cnstnd: Bool,
) -> Int:
    """Reduced gradient of the quadratic model at the Cauchy point."""
    if not cnstnd and col > 0:
        for i in range(n):
            r[i] = -g[i]
    else:
        for i in range(nfree):
            var k = index[i]
            r[i] = -theta * (z[k] - x[k]) - g[k]
        var info = bmv(m, sy, wt, col, c, wa)
        if info != 0:
            return -8
        var pointr = head
        for j in range(col):
            var a1 = wa[j]
            var a2 = theta * wa[col + j]
            for i in range(nfree):
                var k = index[i]
                r[i] = r[i] + wy[k + n * pointr] * a1 + ws[k + n * pointr] * a2
            pointr = (pointr + 1) % m
    return 0


def formk(
    n: Int,
    nsub: Int,
    ind: List[Int],
    nenter: Int,
    ileave: Int,
    indx2: List[Int],
    iupdat: Int,
    updatd: Bool,
    mut wn: List[Float64],
    mut wn1: List[Float64],
    m: Int,
    ws: List[Float64],
    wy: List[Float64],
    sy: List[Float64],
    theta: Float64,
    col: Int,
    head: Int,
    mut scratch: List[Float64],
) -> Int:
    """Form and factor the 2col x 2col subspace matrix K (LEL^T factor in wn)."""
    var m2 = 2 * m
    var upcl: Int
    if updatd:
        if iupdat > m:
            for jy in range(m - 1):
                var js = m + jy
                var count = m - (jy + 1)
                for k in range(count):
                    wn1[jy + 2 * m * jy + k] = wn1[(jy + 1) + 2 * m * (jy + 1) + k]
                for k in range(count):
                    wn1[js + 2 * m * js + k] = wn1[(js + 1) + 2 * m * (js + 1) + k]
                for k in range(m - 1):
                    wn1[m + 2 * m * jy + k] = wn1[(m + 1) + 2 * m * (jy + 1) + k]
        var pbegin = 0
        var pend = nsub
        var dbegin = nsub
        var dend = n
        var iy = col - 1
        var is_ = m + col - 1
        var ipntr = head + col - 1
        if ipntr >= m:
            ipntr -= m
        var jpntr = head
        for jy in range(col):
            var js = m + jy
            var temp1 = Float64(0)
            var temp2 = Float64(0)
            var temp3 = Float64(0)
            for k in range(pbegin, pend):
                var k1 = ind[k]
                temp1 = temp1 + wy[k1 + n * ipntr] * wy[k1 + n * jpntr]
            for k in range(dbegin, dend):
                var k1 = ind[k]
                temp2 = temp2 + ws[k1 + n * ipntr] * ws[k1 + n * jpntr]
                temp3 = temp3 + ws[k1 + n * ipntr] * wy[k1 + n * jpntr]
            wn1[iy + 2 * m * jy] = temp1
            wn1[is_ + 2 * m * js] = temp2
            wn1[is_ + 2 * m * jy] = temp3
            jpntr = (jpntr + 1) % m
        var jy_last = col - 1
        jpntr = head + col - 1
        if jpntr >= m:
            jpntr -= m
        ipntr = head
        for i in range(col):
            var is2 = m + i
            var temp3 = Float64(0)
            for k in range(pbegin, pend):
                var k1 = ind[k]
                temp3 = temp3 + ws[k1 + n * ipntr] * wy[k1 + n * jpntr]
            ipntr = (ipntr + 1) % m
            wn1[is2 + 2 * m * jy_last] = temp3
        upcl = col - 1
    else:
        upcl = col
    var ipntr = head
    for iy in range(upcl):
        var is_ = m + iy
        var jpntr = head
        for jy in range(iy + 1):
            var js = m + jy
            var temp1 = Float64(0)
            var temp2 = Float64(0)
            var temp3 = Float64(0)
            var temp4 = Float64(0)
            for k in range(nenter):
                var k1 = indx2[k]
                temp1 = temp1 + wy[k1 + n * ipntr] * wy[k1 + n * jpntr]
                temp2 = temp2 + ws[k1 + n * ipntr] * ws[k1 + n * jpntr]
            for k in range(ileave, n):
                var k1 = indx2[k]
                temp3 = temp3 + wy[k1 + n * ipntr] * wy[k1 + n * jpntr]
                temp4 = temp4 + ws[k1 + n * ipntr] * ws[k1 + n * jpntr]
            wn1[iy + 2 * m * jy] = wn1[iy + 2 * m * jy] + temp1 - temp3
            wn1[is_ + 2 * m * js] = wn1[is_ + 2 * m * js] - temp2 + temp4
            jpntr = (jpntr + 1) % m
        ipntr = (ipntr + 1) % m
    ipntr = head
    for is_ in range(m, m + upcl):
        var jpntr = head
        for jy in range(upcl):
            var temp1 = Float64(0)
            var temp3 = Float64(0)
            for k in range(nenter):
                var k1 = indx2[k]
                temp1 = temp1 + ws[k1 + n * ipntr] * wy[k1 + n * jpntr]
            for k in range(ileave, n):
                var k1 = indx2[k]
                temp3 = temp3 + ws[k1 + n * ipntr] * wy[k1 + n * jpntr]
            if is_ <= jy + m:
                wn1[is_ + 2 * m * jy] = wn1[is_ + 2 * m * jy] + temp1 - temp3
            else:
                wn1[is_ + 2 * m * jy] = wn1[is_ + 2 * m * jy] - temp1 + temp3
            jpntr = (jpntr + 1) % m
        ipntr = (ipntr + 1) % m
    for iy in range(col):
        var is_ = col + iy
        var is1 = m + iy
        for jy in range(iy + 1):
            var js = col + jy
            var js1 = m + jy
            wn[jy + m2 * iy] = wn1[iy + m2 * jy] / theta
            wn[js + m2 * is_] = wn1[is1 + m2 * js1] * theta
        for jy in range(iy):
            wn[jy + m2 * is_] = -wn1[is1 + m2 * jy]
        for jy in range(iy, col):
            wn[jy + m2 * is_] = wn1[is1 + m2 * jy]
        wn[iy + m2 * iy] = wn[iy + m2 * iy] + sy[iy + m * iy]
    var info = potrf_upper(wn, 0, m2, col)
    if info != 0:
        return -1
    var col2 = 2 * col
    # dtrtrs('U','T','N', col, col, wn, m2, &wn[m2*col], m2): solve per column.
    for rhs in range(col):
        var column = m2 * (col + rhs)
        for i in range(col):
            scratch[i] = wn[column + i]
        _ = trsv_upper(wn, 0, m2, col, scratch, 0, True)
        for i in range(col):
            wn[column + i] = scratch[i]
    for is_ in range(col, col2):
        for js in range(is_, col2):
            wn[is_ + m2 * js] = wn[is_ + m2 * js] + ddot(
                col, wn, m2 * is_, wn, m2 * js
            )
    info = potrf_upper(wn, col + m2 * col, m2, col)
    if info != 0:
        return -2
    return 0


def formt(
    m: Int,
    mut wt: List[Float64],
    sy: List[Float64],
    ss: List[Float64],
    col: Int,
    theta: Float64,
) -> Int:
    """Form and Cholesky-factor T = theta*S'S + L D^{-1} L' (upper)."""
    for j in range(col):
        wt[m * j] = theta * ss[m * j]
    for i in range(1, col):
        for j in range(i, col):
            var k1 = j if i > j else i
            var ddum = Float64(0)
            for k in range(k1):
                ddum = ddum + ((sy[i + m * k] * sy[j + m * k]) / sy[k + m * k])
            wt[i + m * j] = ddum + theta * ss[i + m * j]
    var info = potrf_upper(wt, 0, m, col)
    if info != 0:
        return -3
    return 0


@fieldwise_init
struct FreeChange(Copyable, Movable):
    var nfree: Int
    var nenter: Int
    var ileave: Int
    var wrk: Bool


def freev(
    n: Int,
    nfree_in: Int,
    mut idx: List[Int],
    mut idx2: List[Int],
    iwhere: List[Int],
    updatd: Bool,
    cnstnd: Bool,
    iter: Int,
) -> FreeChange:
    var nenter = 0
    var ileave = n
    if iter > 0 and cnstnd:
        for i in range(nfree_in):
            var k = idx[i]
            if iwhere[k] > 0:
                ileave -= 1
                idx2[ileave] = k
        for i in range(nfree_in, n):
            var k = idx[i]
            if iwhere[k] <= 0:
                idx2[nenter] = k
                nenter += 1
    var wrk = ileave < n or nenter > 0 or updatd
    var nfree = 0
    var iact = n
    for i in range(n):
        if iwhere[i] <= 0:
            idx[nfree] = i
            nfree += 1
        else:
            iact -= 1
            idx[iact] = i
    return FreeChange(nfree, nenter, ileave, wrk)


def matupd(
    n: Int,
    m: Int,
    mut ws: List[Float64],
    mut wy: List[Float64],
    mut sy: List[Float64],
    mut ss: List[Float64],
    d: List[Float64],
    r: List[Float64],
    mut itail: Int,
    iupdat: Int,
    mut col: Int,
    mut head: Int,
    mut theta: Float64,
    rr: Float64,
    dr: Float64,
    stp: Float64,
    dtd: Float64,
):
    if iupdat <= m:
        col = iupdat
        itail = (head + iupdat - 1) % m
    else:
        itail = (itail + 1) % m
        head = (head + 1) % m
    for i in range(n):
        ws[itail * n + i] = d[i]
        wy[itail * n + i] = r[i]
    theta = rr / dr
    if iupdat > m:
        for j in range(1, col):
            for k in range(j):
                ss[m * (j - 1) + k] = ss[1 + m * j + k]
            for k in range(col - j):
                sy[(j - 1) + m * (j - 1) + k] = sy[j + m * j + k]
    var pointr = head
    for j in range(col - 1):
        sy[col - 1 + m * j] = ddot(n, d, 0, wy, pointr * n)
        ss[j + m * (col - 1)] = ddot(n, ws, pointr * n, d, 0)
        pointr = (pointr + 1) % m
    ss[(col - 1) + m * (col - 1)] = dtd if stp == 1.0 else stp * stp * dtd
    sy[(col - 1) + m * (col - 1)] = dr


def subsm(
    n: Int,
    m: Int,
    nsub: Int,
    ind: List[Int],
    l: List[Float64],
    u: List[Float64],
    nbd: List[Int],
    mut x: List[Float64],
    mut d: List[Float64],
    mut xp: List[Float64],
    ws: List[Float64],
    wy: List[Float64],
    theta: Float64,
    xx: List[Float64],
    gg: List[Float64],
    col: Int,
    head: Int,
    mut iword: Int,
    mut wv: List[Float64],
    wn: List[Float64],
) -> Int:
    """Subspace minimization with the v3.0 projection and backtracking step."""
    if nsub <= 0:
        return 0
    var pointr = head
    for i in range(col):
        var temp1 = Float64(0)
        var temp2 = Float64(0)
        for j in range(nsub):
            var k = ind[j]
            temp1 += wy[k + n * pointr] * d[j]
            temp2 += ws[k + n * pointr] * d[j]
        wv[i] = temp1
        wv[col + i] = theta * temp2
        pointr = (pointr + 1) % m
    var m2 = 2 * m
    var col2 = 2 * col
    var info = trsv_upper(wn, 0, m2, col2, wv, 0, True)
    if info != 0:
        return info
    for i in range(col):
        wv[i] = -wv[i]
    info = trsv_upper(wn, 0, m2, col2, wv, 0, False)
    if info != 0:
        return info
    pointr = head
    for jy in range(col):
        var js = col + jy
        for i in range(nsub):
            var k = ind[i]
            d[i] = d[i] + (wy[k + n * pointr] * wv[jy] / theta) + (
                ws[k + n * pointr] * wv[js]
            )
        pointr = (pointr + 1) % m
    var temp = 1.0 / theta
    for i in range(nsub):
        d[i] = temp * d[i]
    iword = 0
    for i in range(n):
        xp[i] = x[i]
    for i in range(nsub):
        var k = ind[i]
        var dk = d[i]
        var xk = x[k]
        if nbd[k] != 0:
            if nbd[k] == 1:
                x[k] = fmax(l[k], xk + dk)
                if x[k] == l[k]:
                    iword = 1
            else:
                if nbd[k] == 2:
                    xk = fmax(l[k], xk + dk)
                    x[k] = fmin(u[k], xk)
                    if x[k] == l[k] or x[k] == u[k]:
                        iword = 1
                else:
                    if nbd[k] == 3:
                        x[k] = fmin(u[k], xk + dk)
                        if x[k] == u[k]:
                            iword = 1
        else:
            x[k] = xk + dk
    if iword == 0:
        return 0
    var dd_p = Float64(0)
    for i in range(n):
        dd_p = dd_p + (x[i] - xx[i]) * gg[i]
    if dd_p > 0.0:
        for i in range(n):
            x[i] = xp[i]
    else:
        return 0
    var alpha = Float64(1)
    var temp1 = Float64(1)
    var ibd = 0
    for i in range(nsub):
        var k = ind[i]
        var dk = d[i]
        if nbd[k] != 0:
            if dk < 0.0 and nbd[k] <= 2:
                var temp2 = l[k] - x[k]
                if temp2 >= 0.0:
                    temp1 = 0.0
                elif dk * alpha < temp2:
                    temp1 = temp2 / dk
            elif dk > 0.0 and nbd[k] >= 2:
                var temp2 = u[k] - x[k]
                if temp2 <= 0.0:
                    temp1 = 0.0
                elif dk * alpha > temp2:
                    temp1 = temp2 / dk
            if temp1 < alpha:
                alpha = temp1
                ibd = i
    if alpha < 1.0:
        var dk = d[ibd]
        var k = ind[ibd]
        if dk > 0.0:
            x[k] = u[k]
            d[ibd] = 0.0
        elif dk < 0.0:
            x[k] = l[k]
            d[ibd] = 0.0
    for i in range(nsub):
        var k = ind[i]
        x[k] = x[k] + alpha * d[i]
    return 0


struct SearchTask:
    """dcsrch task codes (subset of the reference's enum)."""

    comptime start = 0
    comptime fg = 3
    comptime convergence = 4
    comptime warning = 6
    comptime error = 7


struct MoreThuente(Copyable, Movable):
    """Saved dcsrch state; fields are updated only where the reference saves."""

    var brackt: Bool
    var stage: Int
    var ginit: Float64
    var gtest: Float64
    var gx: Float64
    var gy: Float64
    var finit: Float64
    var fx: Float64
    var fy: Float64
    var stx: Float64
    var sty: Float64
    var stmin: Float64
    var stmax: Float64
    var width: Float64
    var width1: Float64
    var task: Int
    var message: Int

    def __init__(out self):
        self.brackt = False
        self.stage = 0
        self.ginit = 0
        self.gtest = 0
        self.gx = 0
        self.gy = 0
        self.finit = 0
        self.fx = 0
        self.fy = 0
        self.stx = 0
        self.sty = 0
        self.stmin = 0
        self.stmax = 0
        self.width = 0
        self.width1 = 0
        self.task = SearchTask.start
        self.message = 0

    def search(
        mut self,
        f: Float64,
        g: Float64,
        mut stp: Float64,
        ftol: Float64,
        gtol: Float64,
        xtol: Float64,
        stpmin: Float64,
        stpmax: Float64,
    ):
        """One reverse-communication step of Moré–Thuente dcsrch."""
        comptime xtrapl = 1.1
        comptime xtrapu = 4.0
        if self.task == SearchTask.start:
            if stp < stpmin:
                self.task = SearchTask.error
                self.message = 706
            if stp > stpmax:
                self.task = SearchTask.error
                self.message = 707
            if g >= 0.0:
                self.task = SearchTask.error
                self.message = 710
            if ftol < 0.0:
                self.task = SearchTask.error
                self.message = 703
            if gtol < 0.0:
                self.task = SearchTask.error
                self.message = 704
            if xtol < 0.0:
                self.task = SearchTask.error
                self.message = 705
            if stpmin < 0.0:
                self.task = SearchTask.error
                self.message = 708
            if stpmax < stpmin:
                self.task = SearchTask.error
                self.message = 709
            if self.task == SearchTask.error:
                return
            self.brackt = False
            self.stage = 1
            self.finit = f
            self.ginit = g
            self.gtest = ftol * self.ginit
            self.width = stpmax - stpmin
            self.width1 = self.width / 0.5
            self.stx = 0.0
            self.fx = self.finit
            self.gx = self.ginit
            self.sty = 0.0
            self.fy = self.finit
            self.gy = self.ginit
            self.stmin = 0.0
            self.stmax = stp + xtrapu * stp
            self.task = SearchTask.fg
            self.message = 0
            return
        var brackt = self.brackt
        var stage = self.stage
        var ginit = self.ginit
        var gtest = self.gtest
        var gx = self.gx
        var gy = self.gy
        var finit = self.finit
        var fx = self.fx
        var fy = self.fy
        var stx = self.stx
        var sty = self.sty
        var stmin = self.stmin
        var stmax = self.stmax
        var width = self.width
        var width1 = self.width1
        var ftest = finit + stp * gtest
        if stage == 1 and f <= ftest and g >= 0.0:
            stage = 2
        if brackt and (stp <= stmin or stp >= stmax):
            self.task = SearchTask.warning
            self.message = 601
        if brackt and (stmax - stmin) <= xtol * stmax:
            self.task = SearchTask.warning
            self.message = 604
        if stp == stpmax and f <= ftest and g <= gtest:
            self.task = SearchTask.warning
            self.message = 602
        if stp == stpmin and (f > ftest or g >= gtest):
            self.task = SearchTask.warning
            self.message = 603
        if f <= ftest and abs(g) <= gtol * (-ginit):
            self.task = SearchTask.convergence
        if (
            self.task == SearchTask.warning
            or self.task == SearchTask.convergence
        ):
            self._save(
                brackt, stage, ginit, gtest, gx, gy, finit, fx, fy, stx, sty,
                stmin, stmax, width, width1,
            )
            return
        if stage == 1 and f <= fx and f > ftest:
            var fm = f - stp * gtest
            var fxm = fx - stx * gtest
            var fym = fy - sty * gtest
            var gm = g - gtest
            var gxm = gx - gtest
            var gym = gy - gtest
            dcstep(stx, fxm, gxm, sty, fym, gym, stp, fm, gm, brackt, stmin, stmax)
            fx = fxm + stx * gtest
            fy = fym + sty * gtest
            gx = gxm + gtest
            gy = gym + gtest
        else:
            dcstep(stx, fx, gx, sty, fy, gy, stp, f, g, brackt, stmin, stmax)
        if brackt:
            if abs(sty - stx) >= 0.66 * width1:
                stp = stx + 0.5 * (sty - stx)
            width1 = width
            width = abs(sty - stx)
        if brackt:
            stmin = fmin(stx, sty)
            stmax = fmax(stx, sty)
        else:
            stmin = stp + xtrapl * (stp - stx)
            stmax = stp + xtrapu * (stp - stx)
        stp = fmax(stp, stpmin)
        stp = fmin(stp, stpmax)
        if (brackt and (stp <= stmin or stp >= stmax)) or (
            brackt and stmax - stmin <= xtol * stmax
        ):
            stp = stx
        self.task = SearchTask.fg
        self.message = 0
        self._save(
            brackt, stage, ginit, gtest, gx, gy, finit, fx, fy, stx, sty,
            stmin, stmax, width, width1,
        )

    def _save(
        mut self,
        brackt: Bool,
        stage: Int,
        ginit: Float64,
        gtest: Float64,
        gx: Float64,
        gy: Float64,
        finit: Float64,
        fx: Float64,
        fy: Float64,
        stx: Float64,
        sty: Float64,
        stmin: Float64,
        stmax: Float64,
        width: Float64,
        width1: Float64,
    ):
        self.brackt = brackt
        self.stage = stage
        self.ginit = ginit
        self.gtest = gtest
        self.gx = gx
        self.gy = gy
        self.finit = finit
        self.fx = fx
        self.fy = fy
        self.stx = stx
        self.sty = sty
        self.stmin = stmin
        self.stmax = stmax
        self.width = width
        self.width1 = width1


def dcstep(
    mut stx: Float64,
    mut fx: Float64,
    mut dx: Float64,
    mut sty: Float64,
    mut fy: Float64,
    mut dy: Float64,
    mut stp: Float64,
    fp: Float64,
    dp: Float64,
    mut brackt: Bool,
    stpmin: Float64,
    stpmax: Float64,
):
    """Safeguarded cubic/quadratic step of Moré and Thuente (1994)."""
    var gamma: Float64
    var p: Float64
    var q: Float64
    var r: Float64
    var s: Float64
    var stpc: Float64
    var stpf: Float64
    var stpq: Float64
    var theta: Float64
    var sgnd = dp * (dx / abs(dx))
    if fp > fx:
        theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp
        s = fmax(abs(theta), fmax(abs(dx), abs(dp)))
        gamma = s * sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s))
        if stp < stx:
            gamma = -gamma
        p = (gamma - dx) + theta
        q = ((gamma - dx) + gamma) + dp
        r = p / q
        stpc = stx + r * (stp - stx)
        stpq = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2.0) * (stp - stx)
        if abs(stpc - stx) < abs(stpq - stx):
            stpf = stpc
        else:
            stpf = stpc + (stpq - stpc) / 2.0
        brackt = True
    elif sgnd < 0.0:
        theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp
        s = fmax(abs(theta), fmax(abs(dx), abs(dp)))
        gamma = s * sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s))
        if stp > stx:
            gamma = -gamma
        p = (gamma - dp) + theta
        q = ((gamma - dp) + gamma) + dx
        r = p / q
        stpc = stp + r * (stx - stp)
        stpq = stp + (dp / (dp - dx)) * (stx - stp)
        if abs(stpc - stp) > abs(stpq - stp):
            stpf = stpc
        else:
            stpf = stpq
        brackt = True
    elif abs(dp) < abs(dx):
        theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp
        s = fmax(abs(theta), fmax(abs(dx), abs(dp)))
        gamma = s * sqrt(
            fmax(0.0, (theta / s) * (theta / s) - (dx / s) * (dp / s))
        )
        if stp > stx:
            gamma = -gamma
        p = (gamma - dp) + theta
        q = (gamma + (dx - dp)) + gamma
        r = p / q
        if r < 0.0 and gamma != 0.0:
            stpc = stp + r * (stx - stp)
        elif stp > stx:
            stpc = stpmax
        else:
            stpc = stpmin
        stpq = stp + (dp / (dp - dx)) * (stx - stp)
        if brackt:
            if abs(stpc - stp) < abs(stpq - stp):
                stpf = stpc
            else:
                stpf = stpq
            if stp > stx:
                stpf = fmin(stp + 0.66 * (sty - stp), stpf)
            else:
                stpf = fmax(stp + 0.66 * (sty - stp), stpf)
        else:
            if abs(stpc - stp) > abs(stpq - stp):
                stpf = stpc
            else:
                stpf = stpq
            stpf = fmin(stpmax, stpf)
            stpf = fmax(stpmin, stpf)
    else:
        if brackt:
            theta = 3.0 * (fp - fy) / (sty - stp) + dy + dp
            s = fmax(abs(theta), fmax(abs(dy), abs(dp)))
            gamma = s * sqrt((theta / s) * (theta / s) - (dy / s) * (dp / s))
            if stp > sty:
                gamma = -gamma
            p = (gamma - dp) + theta
            q = ((gamma - dp) + gamma) + dy
            r = p / q
            stpc = stp + r * (sty - stp)
            stpf = stpc
        elif stp > stx:
            stpf = stpmax
        else:
            stpf = stpmin
    if fp > fx:
        sty = stp
        fy = fp
        dy = dp
    else:
        if sgnd < 0.0:
            sty = stx
            fy = fx
            dy = dx
        stx = stp
        fx = fp
        dx = dp
    stp = stpf
