"""Matrix algebra implemented from scratch on plain nested lists:
addition, subtraction, scalar and matrix multiplication, transpose,
and determinant via recursive cofactor expansion."""

from __future__ import annotations

__all__ = ["Matrix"]


class Matrix:
    def __init__(self, rows: list[list[float]]) -> None:
        if not rows or not rows[0]:
            raise ValueError("a matrix must have at least one row and one column")
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError("every row must have the same number of columns")
        self.rows = [list(row) for row in rows]
        self.num_rows = len(rows)
        self.num_cols = width

    @classmethod
    def identity(cls, size: int) -> "Matrix":
        if size < 1:
            raise ValueError("size must be at least 1")
        return cls([[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)])

    @classmethod
    def zeros(cls, num_rows: int, num_cols: int) -> "Matrix":
        return cls([[0.0] * num_cols for _ in range(num_rows)])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.num_rows, self.num_cols)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Matrix):
            return NotImplemented
        return self.rows == other.rows

    def __repr__(self) -> str:
        return f"Matrix({self.rows!r})"

    def _check_same_shape(self, other: "Matrix", operation: str) -> None:
        if self.shape != other.shape:
            raise ValueError(
                f"cannot {operation} matrices of shape {self.shape} and {other.shape}"
            )

    def __add__(self, other: "Matrix") -> "Matrix":
        self._check_same_shape(other, "add")
        return Matrix(
            [[a + b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(self.rows, other.rows)]
        )

    def __sub__(self, other: "Matrix") -> "Matrix":
        self._check_same_shape(other, "subtract")
        return Matrix(
            [[a - b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(self.rows, other.rows)]
        )

    def scalar_multiply(self, scalar: float) -> "Matrix":
        return Matrix([[value * scalar for value in row] for row in self.rows])

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return self.scalar_multiply(other)
        return self.matrix_multiply(other)

    __rmul__ = __mul__

    def matrix_multiply(self, other: "Matrix") -> "Matrix":
        # A's column count must match B's row count - the standard
        # matrix-multiplication compatibility rule, since each
        # result entry is a dot product between one of A's rows and
        # one of B's columns, which only makes sense if they're the
        # same length.
        if self.num_cols != other.num_rows:
            raise ValueError(
                f"cannot multiply a {self.shape} matrix by a {other.shape} matrix: "
                f"inner dimensions {self.num_cols} and {other.num_rows} don't match"
            )
        result = []
        other_cols = list(zip(*other.rows))
        for row in self.rows:
            result.append([sum(a * b for a, b in zip(row, col)) for col in other_cols])
        return Matrix(result)

    def transpose(self) -> "Matrix":
        return Matrix([list(col) for col in zip(*self.rows)])

    def determinant(self) -> float:
        if self.num_rows != self.num_cols:
            raise ValueError("determinant is only defined for a square matrix")
        return self._determinant_of(self.rows)

    def _determinant_of(self, rows: list[list[float]]) -> float:
        size = len(rows)
        if size == 1:
            return rows[0][0]
        if size == 2:
            return rows[0][0] * rows[1][1] - rows[0][1] * rows[1][0]

        # Cofactor expansion along the first row: for each column,
        # multiply that entry by the determinant of the submatrix
        # left after deleting its row and column, alternating signs
        # - the textbook recursive definition. It's exponential
        # time, acceptable here since this targets small matrices,
        # not a production-scale numerical-linear-algebra workload.
        total = 0.0
        for col in range(size):
            minor = [
                [rows[r][c] for c in range(size) if c != col]
                for r in range(1, size)
            ]
            sign = 1 if col % 2 == 0 else -1
            total += sign * rows[0][col] * self._determinant_of(minor)
        return total
