# Example code from README.md

import margin_matrices as mm

# We can rapidly estimate the (log) number of symmetric non-negative integer 
# matrices with particular row sums (and even diagonal entries) as

row_sums = [3, 3, 2, 2, 2]
log_estimate = mm.log_estimate(row_sums)
print(log_estimate) # 4.741

# Given more time, we can also converge to the true number of such matrices

log_count, log_count_err = mm.log_count(row_sums)
print(f"{log_count} ± {log_count_err}") # 4.849 ± 0.006

# We can also obtain samples from the space of such matrices 

samples = mm.sample(row_sums)
print(samples[0]) 
# [[0 1 1 1 0]
#  [1 0 1 1 0]
#  [1 1 0 0 0]
#  [1 1 0 0 0]
#  [0 0 0 0 0]]

# We can similarly explore spaces of matrices under further constraints. 
# For example, the number of asymmetric binary matrices with given row and column sums

row_sums = [3, 3, 2, 2, 2]
col_sums = [2, 2, 2, 2, 2, 1, 1]
log_count, log_count_err = mm.log_count(row_sums, col_sums)
print(f"{log_count} ± {log_count_err}") # TODO: add example output