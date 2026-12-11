// Functions relevant for the moment-matching approximations of the number of
// matrices

#include <cstdio>
#include <numeric>
#include <vector>

#include "estimates.h"
#include "globals.h"
#include "helpers.h"

// Logarithm of the estimate for the number of symmetric tables with given
// margin and diagonal sum
double log_estimate_fixed_diagonal(std::vector<int> ks, int m_in) {
  // Extract relevant metadata
  int n = ks.size(); // Number of rows/columns
  int m = std::accumulate(ks.begin(), ks.end(), 0) / 2; // Number of edges
  // Get the alpha value
  double alpha_DM;
  if (m_in == 0) {
    alpha_DM = alpha_symmetric_zero_diagonal(n, m);
  } else {
    alpha_DM = alpha_symmetric_constrained(n, m, m_in);
  }

  // Calculate the log of the estimate
  int m_out = m - m_in;
  double log_estimate = log_binom(m_out + alpha * n * (n - 1) / 2 - 1,
                                  alpha * n * (n - 1) / 2 - 1) +
                        log_binom(m_in + alpha * n - 1, alpha * n - 1) -
                        log_binom(2 * m + n * alpha_DM - 1, n * alpha_DM - 1);
  for (int i = 0; i < n; i++) {
    log_estimate += log_binom(ks[i] + alpha_DM - 1, alpha_DM - 1);
  }

  return log_estimate;
}

// Logarithm of the estimate for the number of symmetric tables with given
// margin and unconstrained diagonal sum
double log_estimate_unconstrained_diagonal(std::vector<int> ks) {
  // Extract relevant metadata
  int n = ks.size(); // Number of rows/columns
  int m = std::accumulate(ks.begin(), ks.end(), 0) / 2; // Number of edges

  // Get the alpha value
  double alpha_DM = alpha_symmetric_unconstrained(n, m);

  // Calculate the log of the estimate
  double log_estimate =
      log_binom(m + alpha * n * (n + 1) / 2 - 1, alpha * n * (n + 1) / 2 - 1) -
      log_binom(2 * m + n * alpha_DM - 1, n * alpha_DM - 1);
  for (int i = 0; i < n; i++) {
    log_estimate += log_binom(ks[i] + alpha_DM - 1, alpha_DM - 1);
  }
  return log_estimate;
}

// alpha parameter for an unconstrained diagonal sum
double alpha_symmetric_unconstrained(int n, int m) {
  double numerator = 2 * m + alpha * (1 + n) * (-2 - n + 2 * m * (1 + n));
  double denominator = 2 * m * (2 + n) + (1 + n) * (-2 + alpha * n);
  double result = numerator / (denominator + ALPHA_EPSILON);
  return result;
}

// alpha parameter for a fixed diagonal sum
double alpha_symmetric_constrained(int n, int m, int m_in) {
  double numerator =
      (m * (-2 + n) * (1 + alpha * n) * (4 * m_in - alpha * (-1 + n) * n) +
       2 * m * m * n *
           (1 + alpha * alpha * (-1 + n) * (-1 + n) * n +
            alpha * (1 - n + n * n)) +
       m_in * (-alpha * (-1 + n) * n * (6 - n + alpha * n * n) +
               m_in * (8 + 2 * (-3 + alpha) * n + 2 * alpha * n * n -
                       2 * alpha * n * n * n)));

  // Calculate the denominator
  double denominator =
      (n * (2 * m * m * (-2 + n) * (1 + alpha * n) -
            m * (1 + alpha * n) *
                (4 * m_in * (-2 + n) + (-1 + n) * (2 + alpha * n)) +
            m_in * (alpha * (-1 + n) * n * (6 - n + alpha * n * n) +
                    2 * m_in *
                        (-4 + 3 * n - alpha * n - alpha * n * n +
                         alpha * n * n * n))));

  // Calculate the result
  double result = numerator / (denominator + ALPHA_EPSILON);

  // Switch a negative result to inf
  if (result < 0) {
    result = 10000.0;
  }

  return result;
}

// alpha parameter for zero diagonal sum (case of fixed, but the expression
// simplifies)
double alpha_symmetric_zero_diagonal(int n, int m) {
  // Calculate the numerator
  double numerator = 2 * m + alpha * (2 + 2 * m * (-1 + n) - n) * (-1 + n);

  // Calculate the denominator
  double denominator = 2 * m * (-2 + n) - (-1 + n) * (2 + alpha * n);

  // Calculate the result
  double result = numerator / (denominator + ALPHA_EPSILON);

  // Switch a negative result to inf
  if (result < 0) {
    result = 10000.0;
  }

  return result;
}
