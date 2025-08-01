# margin-matrices

[![Documentation Status][rtd-badge]][rtd-link]
[![PyPI version][pypi-version]][pypi-link]
[![PyPI platforms][pypi-platforms]][pypi-link]
[![codecov][codecov-badge]][codecov-link]

<!-- SPHINX-START -->

<!-- prettier-ignore-start -->
[actions-badge]:            https://github.com/maxjerdee/margin-matrices/workflows/CI/badge.svg
[actions-link]:             https://github.com/maxjerdee/margin-matrices/actions
[conda-badge]:              https://img.shields.io/conda/vn/conda-forge/margin-matrices
[conda-link]:               https://github.com/conda-forge/margin-matrices-feedstock
[github-discussions-badge]: https://img.shields.io/static/v1?label=Discussions&message=Ask&color=blue&logo=github
[github-discussions-link]:  https://github.com/maxjerdee/margin-matrices/discussions
[pypi-link]:                https://pypi.org/project/margin-matrices/
[pypi-platforms]:           https://img.shields.io/pypi/pyversions/margin-matrices
[pypi-version]:             https://img.shields.io/pypi/v/margin-matrices
[rtd-badge]:                https://readthedocs.org/projects/margin-matrices/badge/?version=latest
[rtd-link]:                 https://margin-matrices.readthedocs.io/en/latest/?badge=latest

<!-- prettier-ignore-end -->

### Counting and sampling integer matrices with given margins

##### Maximilian Jerdee

This package provides tools to count and sample integer matrices with given margins, or equivalently networks with given degree sequences. We can also impose a variety of additional constraints on the matrices, such as:
- Matrix symmetry (directed vs undirected graphs).
- Binary matrices (only simple graphs).
- Fixed total sum of diagonal entries (number of self edges).
- Fixed sum of entries in blocks of matrix (number of edges between prescribed groups).
- Dirichlet-multinomial weighting of matrices (control heterogeneity of entries).

The methods implemented are based upon the moment-matching arguments described in [Jerdee, Kirkley, Newman (2022)](https://arxiv.org/abs/2209.14869).

## Installation

`margin-matrices` may be installed through pip
    
```bash
pip install margin-matrices
```

or be built locally by running

```bash
pip install .
```

in the base directory.

## Typical usage

Once installed, the package can be imported as 

```python
import margin_matrices as mm
```

Note that this is not `import margin-matrices`.

Once installed, the package can be used to count and sample matrices. For example, we can rapidly estimate the (log) number of symmetric non-negative integer matrices with particular row_sums as

```python
row_sums = [3, 3, 2, 2, 2]
log_estimate = mm.log_estimate(row_sums)
print(log_estimate) # 4.741
```

Given more time, we can also converge to the true number of such matrices

```python
log_count, log_count_err = mm.log_count(row_sums)
print(f"{log_count} ± {log_count_err}") # 4.849 ± 0.006
```

We can also obtain samples from the space of such matrices 

```python
samples = mm.sample(row_sums)
print(samples[0]) 
# [[0 1 1 1 0]
#  [1 0 1 1 0]
#  [1 1 0 0 0]
#  [1 1 0 0 0]
#  [0 0 0 0 0]]
```

We can similarly explore spaces of matrices under further constraints. For example, the number of asymmetric binary matrices with given row and column sums

```python
row_sums = [3, 3, 2, 2, 2]
col_sums = [2, 2, 2, 2, 2, 1, 1]
log_count, log_count_err = mm.log_count(row_sums, col_sums)
print(f"{log_count} ± {log_count_err}") # TODO: add example output
```

Further usage examples can be found in the `examples` directory of the
repository and the [package documentation][rtd-link].
