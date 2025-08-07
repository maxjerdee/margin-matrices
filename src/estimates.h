#ifndef ESTIMATES_H
#define ESTIMATES_H

double alpha_symmetric_unconstrained(int n, int m);
double alpha_symmetric_constrained(int n, int m, int m_in);
double alpha_symmetric_zero_diagonal(int n, int m);
double log_estimate_fixed_diagonal(std::vector<int> ks, int m_in);
double log_estimate_unconstrained_diagonal(std::vector<int> ks);

#endif // ESTIMATES_H
