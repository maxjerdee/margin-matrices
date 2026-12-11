import margin_matrices as mm
import numpy as np
import matplotlib.pyplot as plt

from margin_matrices import _input_output
from margin_matrices._util import _log_Dirichlet_multinomial_weight, _log_sum_exp, _sample_DM_vector

# alpha_test = 1
# print("alpha_test", alpha_test)
# margin_test = [30,30,30,30,30,30,3,3,3,3]
# print("margin_test", margin_test)

# log_estimates = []
# for mIn in range(np.sum(margin_test) // 2 + 1):
#     log_estimate = mm.log_estimate(margin_test, diagonal_sum = 2 * mIn, alpha = alpha_test)
#     log_estimates.append(log_estimate)

# log_total_weight = _log_sum_exp(np.array(log_estimates))

# for mIn in range(np.sum(margin_test) // 2 + 1):
#     log_estimate = mm.log_estimate(margin_test, diagonal_sum = 2 * mIn, alpha = alpha_test)
#     print(f"mIn: {mIn}, weight: {log_total_weight - log_estimate}, estimate: {log_estimate}")

# for _ in range(10):
#     sample_entropy_tuples = mm.sample(margin_test, alpha=alpha_test, importance_sample=True, n_samples=1, verbose=True)

# sample_entropy_tuples = mm.sample(margin_test, alpha=alpha_test, importance_sample=True, n_samples=100)

# entropies = []
# weights = []

# for (sample, entropy) in sample_entropy_tuples:
#     print(sample)
#     weight = _log_Dirichlet_multinomial_weight(sample, alpha=alpha_test)
#     print(entropy, weight, entropy + weight)
#     entropies.append(entropy)
#     weights.append(weight)

# plt.scatter(entropies, weights)
# plt.xlabel("Entropy")
# plt.ylabel("Weight")
# plt.title("Sample Entropy vs Weight")
# plt.savefig("sample_entropy_vs_weight.png")

# print(mm.log_count([2,2,2,2,2,2,2,2,2,2], binary_matrix=True,verbose=True))

# print(mm.log_count(
#         margin_test, alpha=alpha_test, verbose=True
#     ))

# # Consider a fairly typical margin vector
# test_m = 1000
# test_q = 20
# test_margin = _sample_DM_vector(2*test_m, test_q, alpha=1, seed=42)
# # Sort the margin vector
# test_margin.sort()

# print("Test margin:", test_margin)

# log_estimate_2 = mm.log_estimate(test_margin, force_second_order=True)
# log_estimate_3 = mm.log_estimate(test_margin)
# log_count, log_count_err = mm.log_count(test_margin, verbose=True, timeout=600)
# print(f"Log estimate (2nd order): {log_estimate_2:.3f}")
# print(f"Log estimate (3rd order): {log_estimate_3:.3f}")
# print(f"Log count: {log_count:.3f} ± {log_count_err:.3f}")

# # test_alphas = [0.2, 0.5, 1, 2, 5, 10]
# test_alphas = [1]
# test_m_ins = np.arange(0, test_m + 1, 10)

# for alpha in test_alphas:
#     for m_in in test_m_ins:
#         diagonal_sum = 2 * m_in
#         log_estimate = mm.log_estimate(test_margin, diagonal_sum=2 * m_in, alpha=alpha, verbose=True)
#         print(f"Alpha: {alpha}, m_in: {m_in}, Log Estimate: {log_estimate:.3f}")
#         true_count, true_count_err = mm.log_count(
#             test_margin, diagonal_sum=diagonal_sum, alpha=alpha, verbose=True
#         )
#         print(f"Alpha: {alpha}, m_in: {m_in}, Log Estimate: {log_estimate:.3f}, True Count: {true_count:.3f} ± {true_count_err:.3f}")
# a,b = mm.samples([20, 11, 3], importance_sample=True)[0]
# print(a)
# print(b)
# print(mm.samples([20, 11, 3], importance_sample=True)[0])


# test_m = 1000
# test_q = 4
# test_margin = _sample_DM_vector(2*test_m, test_q, alpha=1)


# Relevant estimate for the LFR model: 0 diagonal sum, alpha = 1000
alpha_test = 1000
print("alpha_test", alpha_test)
test_margin = [349, 215, 596, 422]
# Sort the margin vector
test_margin.sort()
print("Test margin:", test_margin)
log_estimate_2 = mm.log_estimate(test_margin, diagonal_sum = 0, alpha=alpha_test, verbose=True)
print(f"Log estimate (2nd order): {log_estimate_2:.3f}")
log_estimate_2 = mm.log_estimate(test_margin, diagonal_sum = 0, alpha=alpha_test, verbose=True, allow_pseudo=True)
print(f"Log estimate (2nd order), allow_pseudo: {log_estimate_2:.3f}")
# log_count, log_count_err = mm.log_count(test_margin, diagonal_sum = 0, alpha=alpha_test, verbose=True, timeout=60)
# print(f"Log count: {log_count:.3f} ± {log_count_err:.3f}")