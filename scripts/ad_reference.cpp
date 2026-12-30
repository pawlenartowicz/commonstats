// Reference values for P(A2_n > a), the Anderson-Darling statistic of n values against a known distribution.
//
// The Laplace transform M_n(s) = E exp(-s*A2_n) is a chain of n one-dimensional integrals over the ordered uniforms,
// split at 1/2: with F_k the integral over k ordered values below 1/2, M_n = sum_k C(n,k) F_k F_(n-k). Each chain runs
// in y = logit t: a power series below the first panel, 20-point Gauss-Legendre panels above it.
// As n grows M_n(s) goes to sqrt(2 pi s / cos((pi/2) sqrt(1 - 8s))), used for n = 0.
// P follows from the inverse Laplace transform, a trapezoid sum along a contour that depends on the mode.
//
// Build:  g++ -O3 -march=native -ffast-math -fno-finite-math-only -o ad_reference ad_reference.cpp -lquadmath -lm
//         g++ -O2 -DQUAD -o ad_reference_quad ad_reference.cpp -lquadmath
// The first works in 80-bit floats, the second in 128-bit floats, about 50 times slower, for checks.
//
// Modes (numbers are read as decimals; each line of output is a, p and two numbers on the convergence):
//   H n mu phi h umax pan a...   s = -1 + mu*(1 + sin(iu - phi)), step h in u up to umax, one contour for all a; n = 0
//                                is the limit law. For the tail: with mu*(1 - sin(phi)) = x/a, x near 2.5, p keeps its
//                                relative accuracy down to 1e-300 and below. At large n (from 420 on for a small a/n)
//                                p can be wrong while the last column looks good.
//   R n h pan M a...             the line Re s = -CC with step h. M_n over a simple guess is interpolated from M values
//                                on each piece of the line, so many a cost as much as one. p carries the images of
//                                the trapezoid sum, 1/(exp(2 pi CC/h) - 1).
//   B n x phi h pan a...         small n, where p has kinks. P(A2 <= a) is a sum over the ways to cut the ordered
//                                values into blocks; a way enters only for a above its own least value, and its
//                                contour crosses the real axis at x over the distance to it. Costs 2^n. pan is the
//                                least number of panels.
//   S n                          the least value of A2 for every way of B, and how many values join the one before.
// Environment: PC, extra panels per unit of |s| (0.2); CC (0.5) and YM, the end of the line (3000), for mode R.
//
// scripts/gen_ad_table.py builds and runs this program.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <quadmath.h>
#include <vector>

#ifdef QUAD
typedef __float128 T;
#define M1(f) static inline T m_##f(T x) { return f##q(x); }
#define EPS 1e-34Q // rounding
#define FL 1e-20   // a term this far below the largest one may be followed by noise only
#else
typedef long double T;
#define M1(f) static inline T m_##f(T x) { return f##l(x); }
#define EPS 1e-20L
#define FL 1e-14
#endif
M1(exp)
M1(log)
M1(sin)
M1(cos)
M1(sinh)
M1(cosh)
M1(sqrt)
static inline T m_atan2(T a, T b) { return (T)atan2q(a, b); }

struct C {
    T r, i;
    C(T a = 0, T b = 0) : r(a), i(b) {}
};
static inline C operator+(C a, C b) { return C(a.r + b.r, a.i + b.i); }
static inline C operator-(C a, C b) { return C(a.r - b.r, a.i - b.i); }
static inline C operator*(C a, C b) { return C(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r); }
static inline C operator*(C a, T b) { return C(a.r * b, a.i * b); }
static inline C operator/(C a, C b) {
    T d = b.r * b.r + b.i * b.i;
    return C((a.r * b.r + a.i * b.i) / d, (a.i * b.r - a.r * b.i) / d);
}
static T ab(C a) { return m_sqrt(a.r * a.r + a.i * a.i); }
static C cexp_(C a) {
    T e = m_exp(a.r);
    return C(e * m_cos(a.i), e * m_sin(a.i));
}
static C clog_(C a) { return C(m_log(ab(a)), m_atan2(a.i, a.r)); }
static C csqrt_(C a) { return cexp_(clog_(a) * (T)0.5); }
const T PI = (T)3.14159265358979323846264338327950288Q;

// Gauss-Legendre nodes and weights, and Q, the integrals from -1 to each node.
const int m = 20;
T gx[m], gw[m], Q[m][m];
static void gl() {
    for (int i = 0; i < m; i++) {
        T x = -m_cos(PI * (i + (T)0.75) / (m + (T)0.5)), d;
        for (int it = 0; it < 9; it++) {
            T p0 = 1, p1 = x;
            for (int l = 2; l <= m; l++) {
                T p = ((2 * l - 1) * x * p1 - (l - 1) * p0) / l;
                p0 = p1;
                p1 = p;
            }
            d = m * (x * p1 - p0) / (x * x - 1);
            x -= p1 / d;
        }
        gx[i] = x;
        gw[i] = 2 / ((1 - x * x) * d * d);
    }
    std::vector<std::vector<T>> P(m, std::vector<T>(m + 2));
    for (int i = 0; i < m; i++) {
        P[i][0] = 1;
        P[i][1] = gx[i];
        for (int l = 2; l <= m; l++) P[i][l] = ((2 * l - 1) * gx[i] * P[i][l - 1] - (l - 1) * P[i][l - 2]) / l;
    }
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++) {
            T s = (gx[i] + 1) / 2;
            for (int l = 1; l < m; l++) s += P[j][l] * (P[i][l + 1] - P[i][l - 1]) / 2;
            Q[i][j] = gw[j] * s;
        }
}

// The chain with exponents p_k, q_k (k = 1..K, linear in k):
// F[k] = k! * the integral over t_1 < .. < t_k < logistic(yc) of prod t^p (1-t)^q * exp(cs + (k-1)*dcs).
// Path of y = logit t: the ray yc - R*rot, |rot| = 1, from R0 to 0; rot turns against arg(1+s), so nothing cancels.
// `grade` makes the panels narrower towards yc.
void chain(int K, const std::vector<C> &p, const std::vector<C> &q, C cs, C rot, int pan, std::vector<C> &F, T yc = 0,
           bool grade = false, C dcs = C(0)) {
    std::vector<C> al(K + 1), ga(K + 1);
    T big = 1;
    for (int k = 1; k <= K; k++) {
        al[k] = al[k - 1] + p[k] + C(1);
        ga[k] = ga[k - 1] + q[k] + C(1);
        T b = ab(al[k]) + ab(ga[k]);
        if (b > big) big = b;
    }
    T R0 = (m_log(4 * big + 4) + yc) / rot.r;
    bool cut = false;
    if (grade) {
        T S = ab(ga[1] + al[1]) / 2, r1 = 4000 / S, r2 = m_sqrt(400 / S);
        T rc = r1 > r2 ? r1 : r2;
        if (rc < R0) {
            R0 = rc; // the rest is below e^-100, and its series would overflow
            cut = true;
        }
    }
    C y0 = C(yc) + rot * (-R0);
    C l1 = C(0) - clog_(C(1) + cexp_(y0)), lt = y0 + l1, t0 = cexp_(lt);
    std::vector<C> h(K + 1), H(K + 1);
    h[0] = 1;
    H[0] = 1;
    C tj = 1;
    for (int j = 0; j < 200 && !cut; j++) {
        bool done = j > 4;
        if (j) h[0] = 0;
        for (int k = 1; k <= K; k++) {
            C v = h[k - 1] * (T)k;
            if (j) v = v + h[k] * (al[k] + ga[k] + C(j - 1));
            h[k] = v / (al[k] + C(j));
            C a = h[k] * tj;
            H[k] = H[k] + a;
            if (done && ab(a) > EPS * ab(H[k])) done = false;
        }
        tj = tj * t0;
        if (done) break;
    }
    F.assign(K + 1, C(1));
    for (int k = 1; k <= K; k++)
        F[k] = cut ? C(0) : H[k] * cexp_(al[k] * lt + ga[k] * l1 + cs * (T)k + dcs * (T)(k * (k - 1) / 2));
    C w[m], g[m], rat[m], lu[m], lv[m];
    T hh = R0 / pan;
    C dy = rot * (hh / 2);
    C dp = K > 1 ? p[2] - p[1] : C(0), dq = K > 1 ? q[2] - q[1] : C(0);
    for (int pp = 0; pp < pan; pp++) {
        T c = -R0 + hh * (pp + (T)0.5);
        if (grade) {
            T v0 = 1 - (T)pp / pan, v1 = 1 - (T)(pp + 1) / pan;
            v0 = R0 * v0 * v0;
            v1 = R0 * v1 * v1;
            hh = v0 - v1;
            c = -(v0 + v1) / 2;
            dy = rot * (hh / 2);
        }
        for (int j = 0; j < m; j++) {
            C y = C(yc) + rot * (c + hh / 2 * gx[j]);
            lv[j] = C(0) - clog_(C(1) + cexp_(y));
            lu[j] = y + lv[j];
            g[j] = 1;
            rat[j] = cexp_(dp * lu[j] + dq * lv[j] + dcs);
        }
        for (int k = 1; k <= K; k++) {
            if (grade || k % 16 == 1)
                for (int j = 0; j < m; j++)
                    w[j] = cexp_((p[k] + C(1)) * lu[j] + (q[k] + C(1)) * lv[j] + cs + dcs * (T)(k - 1)) * dy;
            else
                for (int j = 0; j < m; j++) w[j] = w[j] * rat[j];
            T fr[m], fi[m];
            for (int j = 0; j < m; j++) {
                C v = w[j] * g[j];
                fr[j] = v.r * k;
                fi[j] = v.i * k;
            }
            C F0 = F[k];
            T a = 0, b = 0;
            for (int j = 0; j < m; j++) {
                a += gw[j] * fr[j];
                b += gw[j] * fi[j];
            }
            for (int i = 0; i < m; i++) {
                T x = 0, y = 0;
                for (int j = 0; j < m; j++) {
                    x += Q[i][j] * fr[j];
                    y += Q[i][j] * fi[j];
                }
                g[i] = C(F0.r + x, F0.i + y);
            }
            F[k] = C(F0.r + a, F0.i + b);
        }
    }
}

static C rotor(C s) {
    C z = s + C(1);
    T th = m_atan2(z.i, z.r) - PI / 2;
    th = th > 0 ? -th : 0;
    return C(m_cos(th), m_sin(th));
}
static T F_(const char *x) { return strtoflt128(x, 0); }
static T PC = getenv("PC") ? F_(getenv("PC")) : (T)0.2;
C Mn(int n, C s, int pan) {
    pan += (int)(PC * ab(s));
    std::vector<C> p(n + 1), q(n + 1), F;
    for (int i = 1; i <= n; i++) {
        p[i] = s * ((T)(2 * i - 1) / n);
        q[i] = s * ((T)(2 * (n - i) + 1) / n);
    }
    chain(n, p, q, s, rotor(s), pan, F);
    C r;
    T b = 1;
    for (int k = 0; k <= n; k++) {
        r = r + F[k] * F[n - k] * b;
        b = b * (n - k) / (k + 1);
    }
    return r;
}
C Minf(C s) {
    C w = csqrt_(C(1) - s * (T)8) * (PI / 2);
    if (w.i < 0) w = C(0) - w;
    C iw(-w.i, w.r);
    C e = cexp_(iw * (T)2);
    C lc = C(0) - iw + clog_(C(1) + e) - C(m_log(2));
    C l = clog_(s * (2 * PI)) - lc;
    return cexp_(l * (T)0.5);
}

// Small n: P(A2 <= a) = the sum over the ways to cut the n ordered values into blocks of (-1)^(n - blocks) times the
// product of the block integrals, in which the order is reversed. R[i][e] is the block of values i to e.
struct Blocks {
    int n;
    std::vector<std::vector<C>> R;
};
// One side of the block of values i to e, up to its middle.
void side(int n, int i, int e, C s, C rot, int pan, std::vector<C> &Lo) {
    int L = e - i + 1;
    std::vector<C> p(L + 1), q(L + 1);
    for (int k = 1; k <= L; k++) {
        int l = e - k + 1;
        p[k] = s * ((T)(2 * l - 1) / n);
        q[k] = s * ((T)(2 * (n - l) + 1) / n);
    }
    T u = (T)(i + e - 1) / (2 * n), a1 = m_log(u), b1 = m_log(1 - u);
    C c1 = C(0) - p[1] * a1 - q[1] * b1, dc = L > 1 ? C(0) - (p[2] - p[1]) * a1 - (q[2] - q[1]) * b1 : C(0);
    chain(L, p, q, c1, rot, pan, Lo, m_log(u / (1 - u)), true, dc);
    T f = 1;
    for (int k = 1; k <= L; k++) {
        f *= k;
        Lo[k] = Lo[k] * (1 / f);
    }
}
void blocks(int n, C s, int pan, Blocks &B) {
    T psi = m_atan2(s.i, s.r), th = psi - PI / 2;
    th = -((th > 0 ? th : 0) + (T)0.35 * m_sin(psi));
    C rot(m_cos(th), m_sin(th));
    B.n = n;
    B.R.assign(n + 2, std::vector<C>(n + 2));
    std::vector<std::vector<std::vector<C>>> Lo(n + 2, std::vector<std::vector<C>>(n + 2));
    for (int i = 1; i <= n; i++)
        for (int e = i; e <= n; e++) side(n, i, e, s, rot, pan, Lo[i][e]);
    for (int i = 1; i <= n; i++)
        for (int e = i; e <= n; e++) {
            int L = e - i + 1;
            C r;
            for (int k = 0; k <= L; k++) r = r + Lo[i][e][k] * Lo[n + 1 - e][n + 1 - i][L - k];
            B.R[i][e] = r;
        }
}
T xl(T x) { return x <= 0 ? 0 : x * m_log(x); }
// The least A2 of every way; bit e-1 of the index joins values e and e+1.
void comps(int n, std::vector<T> &as) {
    as.assign(1 << (n - 1), 0);
    for (int mk = 0; mk < (1 << (n - 1)); mk++) {
        int i = 1;
        T A = -n;
        for (int e = 1; e <= n; e++)
            if (e == n || !((mk >> (e - 1)) & 1)) {
                T u = (T)(i + e - 1) / (2 * n);
                A -= 2 * (e - i + 1) * (xl(u) + xl(1 - u));
                i = e + 1;
            }
        as[mk] = A;
    }
}
// The sum over the ways with their least A2 in [lo, hi).
C compsum(Blocks &B, std::vector<T> &as, T lo, T hi, C s, T a) {
    int n = B.n;
    C S;
    for (int mk = 0; mk < (1 << (n - 1)); mk++)
        if (as[mk] >= lo && as[mk] < hi) {
            int i = 1, nb = 0;
            C r = 1;
            for (int e = 1; e <= n; e++)
                if (e == n || !((mk >> (e - 1)) & 1)) {
                    r = r * B.R[i][e];
                    nb++;
                    i = e + 1;
                }
            r = r * cexp_(s * (a - as[mk]));
            if ((n - nb) & 1) S = S - r;
            else S = S + r;
        }
    T f = 1;
    for (int k = 2; k <= n; k++) f *= k;
    return S * f;
}
void pr(T x) {
    char b[80];
    quadmath_snprintf(b, 80, "%.30Qe", (__float128)x);
    printf("%s ", b);
}

int main(int c, char **v) {
    gl();
    char md = v[1][0];
    int n = atoi(v[2]);
    if (md == 'S') {
        std::vector<T> as;
        comps(n, as);
        for (int k = 0; k < (int)as.size(); k++) {
            pr(as[k]);
            printf("%d\n", __builtin_popcount(k));
        }
        return 0;
    }
    if (md == 'B') {
        T x = F_(v[3]), phi = F_(v[4]), h = F_(v[5]);
        int least_pan = atoi(v[6]);
        std::vector<T> all, as;
        comps(n, all);
        for (int i = 7; i < c; i++) {
            T a = F_(v[i]), S = 0;
            // The share of a way at distance t is about t^((n + joined values)/2). One far below the rounding is left
            // out, as t near 0 would take many panels.
            as = all;
            for (int mk = 0; mk < (int)as.size(); mk++) {
                T t = a - as[mk];
                if (t > 0 && (n + __builtin_popcount(mk)) * m_log(t) < -138) as[mk] = a + 1; // t^(..) < 1e-30
            }
            int tot = 0;
            double worst = 0;
            // ways grouped by their distance t to a, a factor of 2 each, a group on a contour of size 1/t
            T thi = a - all[0] * (1 - (T)1e-18);
            while (thi > 0) {
                T tlo = thi / 2;
                T tmin = thi;
                bool any = false;
                for (T q : as) {
                    T t = a - q;
                    if (t <= thi && t > tlo) {
                        any = true;
                        if (t < tmin) tmin = t;
                    }
                }
                if (!any) {
                    bool more = false;
                    for (T q : as)
                        if (a - q > 0 && a - q <= tlo) more = true;
                    if (!more) break;
                    thi = tlo;
                    continue;
                }
                T mu = x / tmin / (1 - m_sin(phi)), mx = 0, mn = 1;
                // The integrand grows with the width of the contour before it cancels: too few panels give a wrong sum
                // without any other sign.
                int pan = (int)(12 / m_sqrt(m_sqrt(tmin))), k = 0;
                if (pan < least_pan) pan = least_pan;
                for (; k < 400; k++) {
                    T u = k * h, ch = m_cosh(u), sh = m_sinh(u), sp = m_sin(phi), cp = m_cos(phi);
                    C s(mu * (1 - sp * ch), mu * cp * sh), ds(-mu * sp * sh, mu * cp * ch);
                    Blocks B;
                    blocks(n, s, pan, B);
                    C z = compsum(B, as, a - thi, a - tlo, s, a) / s * ds;
                    T az = ab(z);
                    if (!(az < 1e300)) break;
                    if (az > mx) mx = az;
                    T rr = az / mx;
                    if (rr < mn) mn = rr;
                    if (mn < FL && rr > 10 * mn) break;
                    S += z.i * (k ? 1 : (T)0.5) * h / PI;
                    if (rr < 3 * EPS) break;
                }
                tot += k;
                if ((double)mn > worst) worst = (double)mn;
                thi = tlo;
            }
            printf("%s ", v[i]);
            pr(1 - S);
            printf("%d %.1e\n", tot, worst);
            fflush(stdout);
        }
        return 0;
    }
    if (md == 'R') {
        T h = F_(v[3]);
        int pan = atoi(v[4]), MM = atoi(v[5]), na = c - 6;
        std::vector<T> a(na), S(na);
        for (int i = 0; i < na; i++) a[i] = F_(v[6 + i]);
        T cc = getenv("CC") ? F_(getenv("CC")) : (T)0.5;
        T am = -n;
        for (int i = 1; i <= n; i++) {
            T u = (T)(2 * i - 1) / (2 * n);
            am -= 2 * (xl(u) + xl(1 - u));
        }
        bool far = false;
        // The guess: the limit law near the real axis, exp(-s*least A2) far from it.
        auto inf = [&](T y) {
            C s(-cc, y > 0 ? y : (T)1e-25);
            if (far) return cexp_(s * (-am));
            C w = csqrt_(C(1) - s * (T)8) * (PI / 2);
            if (w.i < 0) w = C(0) - w;
            C iw(-w.i, w.r);
            C l = clog_(s * (2 * PI)) + iw - clog_(C(1) + cexp_(iw * (T)2)) + C(m_log(2));
            return cexp_(l * (T)0.5);
        };
        T YM = getenv("YM") ? F_(getenv("YM")) : 3000;
        T lo = 0, hi = (1 - cc) * (T)0.7;
        long k = 0;
        double tail = 0;
        int ev = 0;
        std::vector<C> r(MM);
        std::vector<T> xn(MM), wn(MM);
        for (int pc = 0; pc < 60; pc++) {
            far = lo > 6 * n;
            T best = 0;
            for (int j = 0; j < MM; j++) {
                T t = PI * (j + (T)0.5) / MM;
                xn[j] = (lo + hi) / 2 - (hi - lo) / 2 * m_cos(t);
                wn[j] = (j & 1 ? -1 : 1) * m_sin(t);
                C Mv = Mn(n, C(-cc, xn[j]), pan);
                ev++;
                r[j] = Mv / inf(xn[j]);
                T q = ab(Mv) / (1 + xn[j]);
                if (q > best) best = q;
            }
            for (; k * h < hi; k++) {
                T y = k * h;
                C num;
                T den = 0;
                for (int j = 0; j < MM; j++) {
                    T d = y - xn[j];
                    if (d == 0) {
                        num = r[j];
                        den = 1;
                        break;
                    }
                    T w = wn[j] / d;
                    num = num + r[j] * w;
                    den += w;
                }
                C Mv = num * (1 / den) * inf(y);
                C z0 = Mv / C(-cc, y);
                T f = (k ? 1 : (T)0.5) * h / PI;
                for (int i = 0; i < na; i++) {
                    T e = y * a[i];
                    S[i] += f * (z0.r * m_cos(e) - z0.i * m_sin(e));
                }
            }
            tail = (double)best;
            if (best < 2e-20 || hi > YM) break;
            lo = hi;
            hi *= 1.6;
        }
        for (int i = 0; i < na; i++) {
            printf("%s ", v[6 + i]);
            pr(-S[i] * m_exp(-a[i] * cc));
            printf("%d %.1e\n", ev, tail);
        }
        return 0;
    }
    T mu = F_(v[3]), phi = F_(v[4]), h = F_(v[5]), um = F_(v[6]);
    int pan = atoi(v[7]), o = 8;
    int na = c - o;
    std::vector<T> a(na), S(na), mx(na), mn(na, 1);
    std::vector<bool> stop(na);
    for (int i = 0; i < na; i++) a[i] = F_(v[o + i]);
    int small = 0, nn = 0;
    C last;
    bool init = false;
    for (int k = 0; k * h <= um; k++) {
        T u = k * h;
        T ch = m_cosh(u), sh = m_sinh(u), sp = m_sin(phi), cp = m_cos(phi);
        C s(-1 + mu * (1 - sp * ch), mu * cp * sh), ds(mu * -sp * sh, mu * cp * ch);
        C Mv;
        if (n) Mv = Mn(n, s, pan);
        else {
            Mv = k ? Minf(s) : Minf(C(s.r, 1e-30));
            // the square root changes branch along the way
            if (k == 0 && Mv.r < 0) Mv = C(0) - Mv;
            if (init && (Mv.r * last.r + Mv.i * last.i) < 0) Mv = C(0) - Mv;
            last = Mv;
            init = true;
        }
        nn++;
        bool sm = true;
        for (int i = 0; i < na; i++) {
            C z = cexp_(s * a[i]) * Mv / s * ds;
            T val = z.i * (k ? 1 : (T)0.5) * h / PI;
            T az = ab(z);
            if (az > mx[i]) mx[i] = az;
            T rr = az / mx[i];
            if (stop[i] || (mn[i] < FL && rr > 10 * mn[i])) {
                stop[i] = true;
                continue;
            }
            if (rr < mn[i]) mn[i] = rr;
            S[i] += val;
            if (az > EPS * 3 * mx[i]) sm = false;
        }
        if (sm) {
            if (++small > 1) break;
        } else small = 0;
    }
    bool right = -1 + mu * (1 - m_sin(phi)) > 0;
    for (int i = 0; i < na; i++) {
        printf("%s ", v[o + i]);
        pr(right ? 1 - S[i] : -S[i]);
        printf("%d %.1e\n", nn, (double)mn[i]);
    }
}
