// Row-by-row sequential importance sampler for symmetric non-negative integer matrices
// with given row sums (even diagonal, A_ii = 2 x loops), Dirichlet-multinomial weight alpha.
//
// Rows are filled in decreasing-degree order. Row i chooses its loop count L and its entries
// x_j to every later row in one joint draw:
//   Q(L, x) propto w(L) prod_j w(x_j) * W(n', K'_L) * sum_c pi_c prod_j f_c(r_j - x_j) / Z_c(n', K'_L)
// where n' = rows left, r = residual row sums, K'_L = residual total, W = total weight of all
// symmetric matrices with n' rows and K'_L / 2 edges, and (pi_c, f_c, Z_c) is a distribution on
// the residual row sums: a member of the beta family (beta = 1/a > 0: Dirichlet-multinomial(a);
// beta = 0: multinomial; beta < 0: multivariate hypergeometric with -1/beta balls per row).
//   scoring 0 ("dm"):   one member, a matched to E[T]          (second-order estimate)
//   scoring 1 ("mix3"): 3-point Gauss-Hermite mixture over beta matched to E[T], E[T^2]
// with T = sum_i (k_i - kbar)^2 under the alpha-weighted ensemble of the remaining matrix.
// The members are fitted once per row (at L = 0), so one forward DP per member serves every L.
// The loop count is chosen together with the row, not fixed globally in advance: committing to
// the total number of loops first is what makes the older sampler fail on heterogeneous degrees.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

namespace rowwise {

using ld = long double;
constexpr double NEG_INF = -std::numeric_limits<double>::infinity();
constexpr double POS_INF = std::numeric_limits<double>::infinity();
constexpr double BETA0 = 1e-12;  // |beta| below this: multinomial

// ---------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------
inline double log_sum_exp(const std::vector<double> &v) {
  double mx = NEG_INF;
  for (double x : v) mx = std::max(mx, x);
  if (!std::isfinite(mx)) return mx;
  double s = 0;
  for (double x : v) s += std::exp(x - mx);
  return mx + std::log(s);
}

// Sample an index with probability proportional to exp(lw); returns (index, log prob).
template <class RNG>
std::pair<int, double> sample_log_weights(const std::vector<double> &lw, RNG &rng) {
  double mx = NEG_INF;
  for (double x : lw) mx = std::max(mx, x);
  std::vector<double> c(lw.size());
  double s = 0;
  for (size_t i = 0; i < lw.size(); i++) {
    s += std::isfinite(lw[i]) ? std::exp(lw[i] - mx) : 0.0;
    c[i] = s;
  }
  std::uniform_real_distribution<double> U(0.0, 1.0);
  double u = U(rng) * s;
  size_t i = std::lower_bound(c.begin(), c.end(), u) - c.begin();
  if (i >= lw.size()) i = lw.size() - 1;
  while (!std::isfinite(lw[i]) && i > 0) i--;  // guard against u landing on a zero bin
  return {static_cast<int>(i), lw[i] - mx - std::log(s)};
}

inline double log_total_weight(int n, double m, double alpha) {
  // log C(m + cells - 1, cells - 1), cells = alpha n (n + 1) / 2
  double cells = alpha * n * (n + 1) / 2.0;
  return std::lgamma(m + cells) - std::lgamma(cells) - std::lgamma(m + 1.0);
}

inline double log_entry_weight(int x, double alpha) {
  return std::lgamma(x + alpha) - std::lgamma(alpha) - std::lgamma(x + 1.0);
}

inline double log_f(int y, double beta) {
  if (std::fabs(beta) < BETA0) return -std::lgamma(y + 1.0);
  if (beta > 0) {
    double a = 1.0 / beta;
    return std::lgamma(y + a) - std::lgamma(a) - std::lgamma(y + 1.0);
  }
  double A = -1.0 / beta;
  if (A - y + 1 <= 0) return NEG_INF;
  return std::lgamma(A + 1) - std::lgamma(y + 1.0) - std::lgamma(A - y + 1);
}

inline double log_Z(int n, int K, double beta) {
  if (std::fabs(beta) < BETA0) return K * std::log(static_cast<double>(n)) - std::lgamma(K + 1.0);
  if (beta > 0) {
    double a = 1.0 / beta;
    return std::lgamma(K + n * a) - std::lgamma(n * a) - std::lgamma(K + 1.0);
  }
  double A = -1.0 / beta;
  if (n * A - K + 1 <= 0) return POS_INF;  // member not usable
  return std::lgamma(n * A + 1) - std::lgamma(K + 1.0) - std::lgamma(n * A - K + 1);
}

// ---------------------------------------------------------------------------------------------
// Moments of T = sum_i (k_i - kbar)^2
// ---------------------------------------------------------------------------------------------
inline ld stirling2(int p, int r) {
  static const ld S[5][5] = {{1, 0, 0, 0, 0}, {0, 1, 0, 0, 0}, {0, 1, 1, 0, 0}, {0, 1, 3, 1, 0}, {0, 1, 7, 6, 1}};
  return S[p][r];
}
inline ld rising(ld a, int r) {
  ld out = 1;
  for (int t = 0; t < r; t++) out *= a + t;
  return out;
}
inline ld falling(ld K, int r) {
  ld out = 1;
  for (int t = 0; t < r; t++) out *= K - t;
  return out;
}
inline ld binom_small(int n, int k) {
  static const int C[5][5] = {{1, 0, 0, 0, 0}, {1, 1, 0, 0, 0}, {1, 2, 1, 0, 0}, {1, 3, 3, 1, 0}, {1, 4, 6, 4, 1}};
  return C[n][k];
}

// From raw joint moments R[p][q] = E[k1^p k2^q] (p + q <= 4) of two exchangeable rows with mean
// mu, return (E[T], E[T^2]) for n rows.
inline std::pair<double, double> T_moments_from_raw(const ld R[5][5], ld mu, int n) {
  auto central = [&](int p, int q) {
    ld s = 0;
    for (int a = 0; a <= p; a++)
      for (int b = 0; b <= q; b++) {
        ld pw = 1;
        for (int t = 0; t < p - a + q - b; t++) pw *= -mu;
        s += binom_small(p, a) * binom_small(q, b) * R[a][b] * pw;
      }
    return s;
  };
  ld e2 = central(2, 0), e4 = central(4, 0), e22 = central(2, 2);
  return {static_cast<double>(n * e2), static_cast<double>(n * e4 + (ld)n * (n - 1) * e22)};
}

// (E[T], E[T^2]) for a length-n vector ~ beta-family member (DM(a), a = 1/beta) with total K.
// The DM factorial-moment formula also holds for a < 0 (hypergeometric) and a -> inf.
std::pair<double, double> family_moments(int n, int K, double beta) {
  if (n <= 1) return {0.0, 0.0};
  ld a = std::fabs(beta) < BETA0 ? 1e15L : 1.0L / beta;
  ld R[5][5] = {};
  for (int p = 0; p <= 4; p++)
    for (int q = 0; p + q <= 4; q++) {
      ld s = 0;
      for (int r = 0; r <= p; r++)
        for (int t = 0; t <= q; t++) {
          ld st = stirling2(p, r) * stirling2(q, t);
          if (st == 0) continue;
          s += st * falling(K, r + t) * rising(a, r) * rising(a, t) / rising(n * a, r + t);
        }
      R[p][q] = s;
    }
  return T_moments_from_raw(R, (ld)K / n, n);
}

// E[prod_c y_c^{p_c}] for y ~ DM(a_c) over C classes with total `total`.
ld dm_monomial(const int *p, const ld *a, int C, ld A, ld total) {
  // iterate over r_c in [0, p_c]
  int r[6] = {0, 0, 0, 0, 0, 0};
  ld out = 0;
  while (true) {
    ld coef = 1;
    int R = 0;
    for (int c = 0; c < C; c++) {
      coef *= stirling2(p[c], r[c]);
      R += r[c];
    }
    if (coef != 0) {
      ld num = falling(total, R);
      for (int c = 0; c < C; c++) num *= rising(a[c], r[c]);
      out += coef * num / rising(A, R);
    }
    int c = 0;
    while (c < C) {
      if (r[c] < p[c]) {
        r[c]++;
        break;
      }
      r[c] = 0;
      c++;
    }
    if (c == C) break;
  }
  return out;
}

// (E[T], E[T^2]) under the alpha-weighted ensemble of symmetric matrices with n rows and m
// edges (cells x_ij, i < j, and loop counts l_i form a DM(alpha) vector with total m).
// Classes: x12, x1*, x2*, l1, l2, rest;  k1 = x12 + x1* + 2 l1,  k2 = x12 + x2* + 2 l2.
std::pair<double, double> spread_moments_true(int n, int m, double alpha) {
  if (n <= 1) return {0.0, 0.0};
  ld N = (ld)n * (n + 1) / 2;
  ld a[6] = {alpha, (ld)(n - 2) * alpha, (ld)(n - 2) * alpha, alpha, alpha, (N - 2 * n + 1) * alpha};
  ld A = N * alpha;
  static const ld fact[5] = {1, 1, 2, 6, 24};
  ld R[5][5] = {};
  for (int p = 0; p <= 4; p++)
    for (int q = 0; p + q <= 4; q++) {
      ld s = 0;
      // k1^p = sum p!/(i0! i1! i3!) y0^i0 y1^i1 (2 y3)^i3 ; k2^q likewise with j0, j2, j4
      for (int i0 = 0; i0 <= p; i0++)
        for (int i1 = 0; i0 + i1 <= p; i1++) {
          int i3 = p - i0 - i1;
          ld c1 = fact[p] / (fact[i0] * fact[i1] * fact[i3]) * std::pow(2.0L, i3);
          for (int j0 = 0; j0 <= q; j0++)
            for (int j2 = 0; j0 + j2 <= q; j2++) {
              int j4 = q - j0 - j2;
              ld c2 = fact[q] / (fact[j0] * fact[j2] * fact[j4]) * std::pow(2.0L, j4);
              int pw[6] = {i0 + j0, i1, j2, i3, j4, 0};
              s += c1 * c2 * dm_monomial(pw, a, 6, A, m);
            }
        }
      R[p][q] = s;
    }
  return T_moments_from_raw(R, 2.0L * m / n, n);
}

// ---------------------------------------------------------------------------------------------
// Fitting the scoring distribution
// ---------------------------------------------------------------------------------------------
const double GH_Z[3] = {-std::sqrt(3.0), 0.0, std::sqrt(3.0)};
const double GH_W[3] = {1.0 / 6, 2.0 / 3, 1.0 / 6};

struct Members {
  int count = 1;
  double log_pi[3] = {0, 0, 0};
  double beta[3] = {0, 0, 0};
  int branch = 0;  // 0 second order / single, 1 two-moment, 2 pinned
};

inline double matched_beta(int n, int K, double ET) {
  if (n <= 1 || K <= 1) return 0.0;
  double V = ET * n / (static_cast<double>(K) * (n - 1));
  if (V <= 1) return 0.0;  // under-dispersed beyond any DM: multinomial is closest
  double a = (K - V) / (n * (V - 1));
  if (a <= 0) a = 1e-8;
  return 1.0 / a;
}

// Brent's method on [a, b] with f(a), f(b) of opposite sign.
template <class F>
double brent(F f, double a, double b, double fa, double fb, double tol = 1e-14, int maxit = 200) {
  if (fa == 0) return a;
  if (fb == 0) return b;
  double c = a, fc = fa, d = b - a, e = d;
  for (int it = 0; it < maxit; it++) {
    if ((fb > 0) == (fc > 0)) {
      c = a; fc = fa; d = b - a; e = d;
    }
    if (std::fabs(fc) < std::fabs(fb)) {
      a = b; b = c; c = a; fa = fb; fb = fc; fc = fa;
    }
    double tol1 = 2 * 1e-16 * std::fabs(b) + 0.5 * tol * std::max(1.0, std::fabs(b));
    double xm = 0.5 * (c - b);
    if (std::fabs(xm) <= tol1 || fb == 0) return b;
    if (std::fabs(e) >= tol1 && std::fabs(fa) > std::fabs(fb)) {
      double s = fb / fa, p, q;
      if (a == c) {
        p = 2 * xm * s; q = 1 - s;
      } else {
        double qq = fa / fc, r = fb / fc;
        p = s * (2 * xm * qq * (qq - r) - (b - a) * (r - 1));
        q = (qq - 1) * (r - 1) * (s - 1);
      }
      if (p > 0) q = -q;
      p = std::fabs(p);
      if (2 * p < std::min(3 * xm * q - std::fabs(tol1 * q), std::fabs(e * q))) {
        e = d; d = p / q;
      } else {
        d = xm; e = d;
      }
    } else {
      d = xm; e = d;
    }
    a = b; fa = fb;
    b += std::fabs(d) > tol1 ? d : (xm > 0 ? tol1 : -tol1);
    fb = f(b);
  }
  return b;
}

// Clamped 3-point mixture over beta matched to (ET, ET2); see matcount/estimators.py mix3_fit.
//   1. Var_true(T) <= Var_DM(T) at the matched beta: single member (second order).
//   2. else c(s) matches E[T] for each spread s; s solves the E[T^2] match, with the lowest
//      node kept >= beta_min = -1/(K-1) (every member a proper distribution);
//   3. if even the largest allowed s leaves E[T^2] short: pin the lowest node at beta_min and
//      match E[T] only.
Members fit_mix3(int n, int K, double ET, double ET2) {
  Members M;
  double c0 = matched_beta(n, K, ET);
  M.beta[0] = c0;
  if (n <= 1 || K <= 1) return M;
  auto [Ed, Ed2] = family_moments(n, K, c0);
  if (!(ET2 - ET * ET > Ed2 - Ed * Ed)) return M;
  const double beta_min = -1.0 / (K - 1);
  const double r3 = std::sqrt(3.0);
  auto mix = [&](double c, double s) {
    double e1 = 0, e2 = 0;
    for (int j = 0; j < 3; j++) {
      auto [m1, m2] = family_moments(n, K, c + s * GH_Z[j]);
      e1 += GH_W[j] * m1;
      e2 += GH_W[j] * m2;
    }
    return std::make_pair(e1, e2);
  };
  // c(s): E[T] match for spread s; c >= beta_min + sqrt(3) s. Returns NaN if impossible.
  auto c_of_s = [&](double s) {
    double lo = beta_min + r3 * s;
    auto f = [&](double c) { return mix(c, s).first - ET; };
    double flo = f(lo);
    if (flo > 0) return std::nan("");
    double hi = std::max(lo, c0) + 1.0 / K + 1e-12;
    double fhi = f(hi);
    int guard = 0;
    while (fhi < 0 && guard++ < 200) {
      hi = lo + 2 * (hi - lo) + 1.0 / K;
      fhi = f(hi);
    }
    if (fhi < 0) return std::nan("");
    return brent(f, lo, hi, flo, fhi);
  };
  // pinned point: s = (c - beta_min)/sqrt(3), E[T] matched
  auto fpin = [&](double c) { return mix(c, (c - beta_min) / r3).first - ET; };
  double lo = beta_min + 1e-15 * std::max(1.0, std::fabs(beta_min));
  double flo = fpin(lo);
  double hi = std::max(c0, beta_min) + 1.0 / K;
  double fhi = fpin(hi);
  int guard = 0;
  while (fhi < 0 && guard++ < 200) {
    hi = beta_min + 2 * (hi - beta_min) + 1.0 / K;
    fhi = fpin(hi);
  }
  if (!(flo < 0 && fhi > 0)) return M;  // no admissible spread: second order
  double c_pin = brent(fpin, lo, hi, flo, fhi);
  double s_pin = (c_pin - beta_min) / r3;
  auto g = [&](double s) {
    double c = c_of_s(s);
    if (std::isnan(c)) return 1e300;
    return (mix(c, s).second - ET2) / ET2;
  };
  double g_pin = (mix(c_pin, s_pin).second - ET2) / ET2;
  double c, s;
  if (g_pin <= 0) {  // even the widest admissible mixture is not dispersed enough
    c = c_pin; s = s_pin; M.branch = 2;
  } else {
    double g0 = g(0.0);
    if (g0 >= 0) return M;
    s = brent(g, 0.0, s_pin, g0, g_pin, 1e-14);
    c = c_of_s(s);
    if (std::isnan(c)) { c = c_pin; s = s_pin; M.branch = 2; }
    else M.branch = 1;
  }
  M.count = 3;
  for (int j = 0; j < 3; j++) {
    M.log_pi[j] = std::log(GH_W[j]);
    M.beta[j] = c + s * GH_Z[j];
  }
  return M;
}

// ---------------------------------------------------------------------------------------------
// The sampler
// ---------------------------------------------------------------------------------------------
class RowSampler {
 public:
  RowSampler(std::vector<int> ks, double alpha, int scoring) : alpha_(alpha), scoring_(scoring) {
    if (!(alpha > 0) || !std::isfinite(alpha)) throw std::invalid_argument("alpha must be positive and finite");
    long long tot = 0;
    for (int k : ks) {
      if (k < 0) throw std::invalid_argument("row sums must be non-negative");
      tot += k;
    }
    if (tot % 2) throw std::invalid_argument("row sums must have an even total");
    n_full_ = ks.size();
    // order: decreasing degree, zero rows dropped
    for (int i = 0; i < n_full_; i++)
      if (ks[i] > 0) order_.push_back(i);
    std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return ks[a] > ks[b]; });
    for (int i : order_) k_.push_back(ks[i]);
    n_ = k_.size();
    kmax_ = n_ ? k_[0] : 0;
    K_ = static_cast<int>(tot);
    lew_.resize(kmax_ + 1);
    for (int x = 0; x <= kmax_; x++) lew_[x] = log_entry_weight(x, alpha_);
  }

  // One draw. Fills A (n_full x n_full, if non-null) and returns log w(A) - log Q(A).
  template <class RNG>
  double sample(RNG &rng, std::vector<int> *A) {
    std::vector<int> res = k_;
    if (A) A->assign(static_cast<size_t>(n_full_) * n_full_, 0);
    double logw = 0;
    for (int i = 0; i < n_; i++) {
      const int ki = res[i];
      const int n_left = n_ - i - 1;
      if (n_left == 0) {
        if (ki % 2) return NEG_INF;
        int L = ki / 2;
        logw += lew_[L];
        if (A) (*A)[idx(i, i)] = 2 * L;
        break;
      }
      long long rest_sum = 0;
      int rest_max = 0;
      for (int j = i + 1; j < n_; j++) {
        rest_sum += res[j];
        rest_max = std::max(rest_max, res[j]);
      }
      const int K0 = static_cast<int>(rest_sum) - ki;  // residual total if L = 0
      const Members &mem = members(n_left, std::max(K0, 0));
      // member tables: log f_c(y) for y = 0..rest_max, column factors, forward DP
      const int S_max = ki;
      std::vector<std::vector<double>> logf_tab(mem.count, std::vector<double>(rest_max + 1));
      for (int c = 0; c < mem.count; c++)
        for (int y = 0; y <= rest_max; y++) logf_tab[c][y] = log_f(y, mem.beta[c]);
      // F[c][j][s], j = 0..n_left (F[c][0] = delta_0)
      std::vector<std::vector<double>> F(mem.count, std::vector<double>(static_cast<size_t>(n_left + 1) * (S_max + 1), NEG_INF));
      std::vector<double> lin_prev(S_max + 1), lin_g(S_max + 1), lin_new(S_max + 1), lg(S_max + 1);
      for (int c = 0; c < mem.count; c++) {
        double *Fc = F[c].data();
        Fc[0] = 0.0;
        for (int j = 0; j < n_left; j++) {
          const int y = res[i + 1 + j];
          const int xmax = std::min(y, S_max);
          const double *prev = Fc + static_cast<size_t>(j) * (S_max + 1);
          double *next = Fc + static_cast<size_t>(j + 1) * (S_max + 1);
          double mp = NEG_INF, mg = NEG_INF;
          for (int s = 0; s <= S_max; s++) mp = std::max(mp, prev[s]);
          for (int x = 0; x <= xmax; x++) {
            lg[x] = lew_[x] + logf_tab[c][y - x];
            mg = std::max(mg, lg[x]);
          }
          if (!std::isfinite(mp) || !std::isfinite(mg)) continue;  // stays -inf
          for (int s = 0; s <= S_max; s++) lin_prev[s] = std::isfinite(prev[s]) ? std::exp(prev[s] - mp) : 0.0;
          for (int x = 0; x <= xmax; x++) lin_g[x] = std::isfinite(lg[x]) ? std::exp(lg[x] - mg) : 0.0;
          for (int s = 0; s <= S_max; s++) {
            double acc = 0;
            const int xm = std::min(xmax, s);
            for (int x = 0; x <= xm; x++) acc += lin_prev[s - x] * lin_g[x];
            next[s] = acc > 0 ? std::log(acc) + mp + mg : NEG_INF;
          }
        }
      }
      // choose (L, member)
      std::vector<double> lws;
      std::vector<std::pair<int, int>> opts;
      for (int L = 0; 2 * L <= ki; L++) {
        const int S = ki - 2 * L;
        const long long KL = static_cast<long long>(K0) + 2 * L;
        if (KL < 0 || S > rest_sum) continue;
        const double base = lew_[L] + log_total_weight(n_left, KL / 2.0, alpha_);
        for (int c = 0; c < mem.count; c++) {
          const double lz = log_Z(n_left, static_cast<int>(KL), mem.beta[c]);
          if (!std::isfinite(lz)) continue;
          const double v = F[c][static_cast<size_t>(n_left) * (S_max + 1) + S];
          if (!std::isfinite(v)) continue;
          opts.push_back({L, c});
          lws.push_back(base + mem.log_pi[c] + v - lz);
        }
      }
      if (opts.empty()) return NEG_INF;
      const double lnorm = log_sum_exp(lws);
      auto [pick, lp_pick] = sample_log_weights(lws, rng);
      (void)lp_pick;
      const int L = opts[pick].first, cpick = opts[pick].second;
      const int S = ki - 2 * L;
      // backward sampling of x from member cpick
      std::vector<int> x(n_left, 0);
      {
        const double *Fc = F[cpick].data();
        int s = S;
        std::vector<double> lw;
        for (int j = n_left - 1; j >= 0; j--) {
          const int y = res[i + 1 + j];
          const int xmax = std::min(y, s);
          lw.assign(xmax + 1, NEG_INF);
          const double *prev = Fc + static_cast<size_t>(j) * (S_max + 1);
          for (int xx = 0; xx <= xmax; xx++) lw[xx] = prev[s - xx] + lew_[xx] + logf_tab[cpick][y - xx];
          auto [xi, lq] = sample_log_weights(lw, rng);
          (void)lq;
          x[j] = xi;
          s -= xi;
        }
      }
      // log Q of the realized (L, x): a mixture over members
      const long long KL = static_cast<long long>(K0) + 2 * L;
      const double base = lew_[L] + log_total_weight(n_left, KL / 2.0, alpha_);
      std::vector<double> terms;
      double sum_lew = 0;
      for (int j = 0; j < n_left; j++) sum_lew += lew_[x[j]];
      for (int c = 0; c < mem.count; c++) {
        const double lz = log_Z(n_left, static_cast<int>(KL), mem.beta[c]);
        if (!std::isfinite(lz)) continue;
        double t = mem.log_pi[c] - lz + sum_lew;
        for (int j = 0; j < n_left; j++) t += logf_tab[c][res[i + 1 + j] - x[j]];
        terms.push_back(t);
      }
      const double logQ = base + log_sum_exp(terms) - lnorm;
      logw += lew_[L] + sum_lew - logQ;
      if (A) {
        (*A)[idx(i, i)] = 2 * L;
        for (int j = 0; j < n_left; j++) {
          (*A)[idx(i, i + 1 + j)] = x[j];
          (*A)[idx(i + 1 + j, i)] = x[j];
        }
      }
      res[i] = 0;
      for (int j = 0; j < n_left; j++) res[i + 1 + j] -= x[j];
    }
    return logw;
  }

  int n_full() const { return n_full_; }

 private:
  size_t idx(int a, int b) const { return static_cast<size_t>(order_[a]) * n_full_ + order_[b]; }

  const Members &members(int n_left, int K) {
    const long long key = static_cast<long long>(n_left) * (static_cast<long long>(K_) + 2) + K;
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;
    Members M;
    if (n_left > 1 && K > 0) {
      auto [ET, ET2] = spread_moments_true(n_left, K / 2, alpha_);
      if (scoring_ == 0) {
        M.beta[0] = matched_beta(n_left, K, ET);
      } else {
        M = fit_mix3(n_left, K, ET, ET2);
      }
    }
    return cache_.emplace(key, M).first->second;
  }

  double alpha_;
  int scoring_;
  int n_full_ = 0, n_ = 0, kmax_ = 0, K_ = 0;
  std::vector<int> order_, k_;
  std::vector<double> lew_;
  std::unordered_map<long long, Members> cache_;
};

inline int scoring_code(const std::string &s) {
  if (s == "dm") return 0;
  if (s == "mix3") return 1;
  throw std::invalid_argument("scoring must be 'dm' or 'mix3'");
}

}  // namespace rowwise

// ---------------------------------------------------------------------------------------------
// Python bindings
// ---------------------------------------------------------------------------------------------
std::pair<py::array_t<int>, double> sample_symmetric_rowwise(const std::vector<int> &ks, double alpha,
                                                              long long seed, const std::string &scoring) {
  rowwise::RowSampler S(ks, alpha, rowwise::scoring_code(scoring));
  std::mt19937_64 rng(static_cast<unsigned long long>(seed));
  std::vector<int> A;
  double logw = S.sample(rng, &A);
  const int n = S.n_full();
  py::array_t<int> M({n, n});
  auto r = M.mutable_unchecked<2>();
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) r(i, j) = A[static_cast<size_t>(i) * n + j];
  // entropy = -log Q(A) = log w/Q - log w(A)
  double log_wA = 0;
  for (int i = 0; i < n; i++) {
    log_wA += rowwise::log_entry_weight(A[static_cast<size_t>(i) * n + i] / 2, alpha);
    for (int j = i + 1; j < n; j++) log_wA += rowwise::log_entry_weight(A[static_cast<size_t>(i) * n + j], alpha);
  }
  return {M, logw - log_wA};
}

py::array_t<double> log_weights_symmetric_rowwise(const std::vector<int> &ks, double alpha, long long seed,
                                                  const std::string &scoring, int n_samples, double max_seconds) {
  rowwise::RowSampler S(ks, alpha, rowwise::scoring_code(scoring));
  std::mt19937_64 rng(static_cast<unsigned long long>(seed));
  std::vector<double> out;
  out.reserve(n_samples);
  auto t0 = std::chrono::steady_clock::now();
  for (int t = 0; t < n_samples; t++) {
    out.push_back(S.sample(rng, nullptr));
    if (max_seconds > 0) {
      double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (el > max_seconds) break;
    }
  }
  return py::array_t<double>(out.size(), out.data());
}

PYBIND11_MODULE(sample_rowwise, m) {
  m.doc() = "Row-by-row sequential importance sampler for symmetric matrices with given row sums.";
  m.def("sample_symmetric_rowwise", &sample_symmetric_rowwise, py::arg("row_sums"), py::arg("alpha"),
        py::arg("seed"), py::arg("scoring") = "mix3",
        "One draw: (matrix, entropy = -log Q(matrix)).");
  m.def("log_weights_symmetric_rowwise", &log_weights_symmetric_rowwise, py::arg("row_sums"), py::arg("alpha"),
        py::arg("seed"), py::arg("scoring") = "mix3", py::arg("n_samples") = 1, py::arg("max_seconds") = 0.0,
        "Many draws: array of log w(A) - log Q(A); their mean of exp estimates the weighted count.");
  m.def("_spread_moments_true", &rowwise::spread_moments_true);
  m.def("_family_moments", &rowwise::family_moments);
  m.def("_fit_mix3", [](int n, int K, double ET, double ET2) {
    auto M = rowwise::fit_mix3(n, K, ET, ET2);
    std::vector<double> b(M.beta, M.beta + M.count), lp(M.log_pi, M.log_pi + M.count);
    return std::make_tuple(b, lp, M.branch);
  });
}
