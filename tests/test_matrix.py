import pytest

from matrix_ops import Matrix


class TestConstruction:
    def test_ragged_rows_raise(self):
        with pytest.raises(ValueError):
            Matrix([[1, 2], [3]])

    def test_empty_matrix_raises(self):
        with pytest.raises(ValueError):
            Matrix([])

    def test_shape_reports_rows_and_columns(self):
        assert Matrix([[1, 2, 3], [4, 5, 6]]).shape == (2, 3)

    def test_identity_has_ones_on_the_diagonal_and_zeros_elsewhere(self):
        assert Matrix.identity(3).rows == [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]

    def test_zeros_produces_a_matrix_of_the_given_shape_filled_with_zero(self):
        z = Matrix.zeros(2, 3)
        assert z.shape == (2, 3)
        assert all(value == 0.0 for row in z.rows for value in row)


class TestEquality:
    def test_matrices_with_equal_values_are_equal(self):
        assert Matrix([[1, 2], [3, 4]]) == Matrix([[1, 2], [3, 4]])

    def test_matrices_with_different_values_are_not_equal(self):
        assert Matrix([[1, 2], [3, 4]]) != Matrix([[1, 2], [3, 5]])


class TestAdditionAndSubtraction:
    def test_add_two_matrices(self):
        a = Matrix([[1, 2], [3, 4]])
        b = Matrix([[5, 6], [7, 8]])
        assert (a + b).rows == [[6, 8], [10, 12]]

    def test_subtract_two_matrices(self):
        a = Matrix([[5, 6], [7, 8]])
        b = Matrix([[1, 2], [3, 4]])
        assert (a - b).rows == [[4, 4], [4, 4]]

    def test_adding_mismatched_shapes_raises(self):
        with pytest.raises(ValueError):
            Matrix([[1, 2], [3, 4]]) + Matrix([[1, 2, 3]])


class TestScalarMultiplication:
    def test_scalar_multiply_scales_every_entry(self):
        a = Matrix([[1, 2], [3, 4]])
        assert (a * 2).rows == [[2, 4], [6, 8]]

    def test_scalar_multiply_is_commutative_with_rmul(self):
        a = Matrix([[1, 2], [3, 4]])
        assert (2 * a).rows == (a * 2).rows


class TestMatrixMultiplication:
    def test_multiply_two_compatible_matrices(self):
        a = Matrix([[1, 2], [3, 4]])
        b = Matrix([[5, 6], [7, 8]])
        assert (a * b).rows == [[19, 22], [43, 50]]

    def test_multiply_by_identity_returns_the_original_matrix(self):
        a = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
        identity = Matrix.identity(3)
        assert (a * identity).rows == a.rows

    def test_multiplying_incompatible_shapes_raises(self):
        a = Matrix([[1, 2], [3, 4]])
        b = Matrix([[1, 2, 3]])
        with pytest.raises(ValueError):
            a.matrix_multiply(b)

    def test_multiplying_rectangular_matrices_with_compatible_inner_dimension(self):
        a = Matrix([[1, 2, 3]])  # 1x3
        b = Matrix([[4], [5], [6]])  # 3x1
        assert (a * b).rows == [[32]]


class TestTranspose:
    def test_transpose_of_a_rectangular_matrix(self):
        a = Matrix([[1, 2, 3], [4, 5, 6]])
        assert a.transpose().rows == [[1, 4], [2, 5], [3, 6]]

    def test_transposing_twice_returns_the_original(self):
        a = Matrix([[1, 2], [3, 4], [5, 6]])
        assert a.transpose().transpose().rows == a.rows


class TestDeterminant:
    def test_determinant_of_a_1x1_matrix(self):
        assert Matrix([[7]]).determinant() == 7

    def test_determinant_of_a_2x2_matrix(self):
        assert Matrix([[1, 2], [3, 4]]).determinant() == 1 * 4 - 2 * 3

    def test_determinant_of_a_3x3_matrix_matches_a_hand_computed_value(self):
        a = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
        assert a.determinant() == -3

    def test_determinant_of_the_identity_is_always_one(self):
        for size in range(1, 5):
            assert Matrix.identity(size).determinant() == 1.0

    def test_determinant_of_a_singular_matrix_is_zero(self):
        singular = Matrix([[1, 2], [2, 4]])  # second row is a multiple of the first
        assert singular.determinant() == 0

    def test_determinant_of_a_non_square_matrix_raises(self):
        with pytest.raises(ValueError):
            Matrix([[1, 2, 3], [4, 5, 6]]).determinant()

    def test_swapping_two_rows_negates_the_determinant(self):
        """A standard linear-algebra property, useful as an
        independent correctness check on cofactor expansion that
        doesn't rely on hand-computing the expected value."""
        a = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
        swapped = Matrix([a.rows[1], a.rows[0], a.rows[2]])
        assert swapped.determinant() == -a.determinant()
