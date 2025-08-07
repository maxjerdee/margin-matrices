import margin_matrices as mm
import numpy as np
import matplotlib.pyplot as plt

from margin_matrices import _input_output
from margin_matrices._util import _log_Dirichlet_multinomial_weight, _log_sum_exp

alpha_test = 1
print("alpha_test", alpha_test)
margin_test = [30,30,30,30,30,30,3,3,3,3]
print("margin_test", margin_test)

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

print(mm.log_count(
        margin_test, alpha=alpha_test, verbose=True
    ))

