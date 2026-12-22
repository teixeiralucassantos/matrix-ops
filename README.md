# matrix-ops

Matrix algebra implemented entirely from scratch on plain nested
lists: addition, subtraction, scalar and matrix multiplication,
transpose, and determinant via recursive cofactor expansion.

## Decisions worth knowing

- **Determinant uses recursive cofactor expansion along the first
  row**, the textbook recursive definition: for each column,
  multiply that entry by the determinant of the submatrix left after
  deleting its row and column, alternating signs. This is
  exponential time in matrix size, which is a deliberate trade-off -
  acceptable for the small matrices this targets, not a replacement
  for a production-scale numerical-linear-algebra library using LU
  decomposition.
- **Matrix multiplication checks that the left matrix's column count
  matches the right matrix's row count before doing any work** -
  the standard compatibility rule, since each result entry is a dot
  product between one of the left matrix's rows and one of the
  right matrix's columns, which only makes sense if they're the same
  length. Getting this wrong would either crash with a confusing
  `zip`-related error or, worse, silently truncate to the shorter
  length and produce a wrong result.
- **`__mul__` dispatches between scalar and matrix multiplication**
  based on the other operand's type, so `matrix * 2` and
  `matrix_a * matrix_b` both work through the same `*` operator -
  matching how matrix notation is normally written and read.

## Usage

```python
from matrix_ops import Matrix

a = Matrix([[1, 2], [3, 4]])
b = Matrix([[5, 6], [7, 8]])

a + b              # Matrix([[6, 8], [10, 12]])
a * b              # matrix multiplication
a * 2              # scalar multiplication
a.transpose()
a.determinant()    # -2
```

## Tests

`pytest` (25 tests) plus an end-to-end demo: applying a 2D rotation
matrix to a set of points, confirming composing two 45-degree
rotations matches one 90-degree rotation directly, and the
row-swap-negates-determinant property checked on a 4x4 matrix.

- `test_swapping_two_rows_negates_the_determinant` and the demo's
  rotation-composition check are both independent correctness
  checks that don't rely on a hand-computed expected value - useful
  since there's no external reference implementation (like numpy)
  available to cross-check against here.
- `test_multiply_by_identity_returns_the_original_matrix` is the
  direct regression coverage for matrix-multiplication correctness
  on a non-trivial 3x3 case.

## Known limitations

- No matrix inverse or linear-system solver - only the operations
  listed above are implemented.
- Determinant computation is exponential time (cofactor expansion),
  so it is impractical for large matrices; it is intended for small,
  illustrative use, not performance-critical numerical work.
- No complex-number support; all entries are treated as plain
  Python `int`/`float` values.
