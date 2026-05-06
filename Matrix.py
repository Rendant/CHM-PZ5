EPS = 10**-15


class Matrix:
    def __init__(self, data=None, rows=None, cols=None, fill=0):
        if data is not None:
            row_length = len(data[0])
            self.data = [row[:] for row in data]
            self.rows = len(data)
            self.cols = row_length
            return

        if rows is None or cols is None:
            raise ValueError("Введите данные матрицы или количество строк и столбцов.")

        self.rows = rows
        self.cols = cols
        self.data = []
        for _ in range(rows):
            row = []
            for _ in range(cols):
                row.append(fill)
            self.data.append(row)

    def __str__(self):
        return "\n".join(" ".join(f"{value}" for value in row) for row in self.data)

    def __add__(self, other):
        if self.rows != other.rows or self.cols != other.cols:
            raise ValueError("Матрицы должны быть одинаковой размерности.")

        result = []
        for i in range(self.rows):
            row = []
            for j in range(self.cols):
                row.append(self.data[i][j] + other.data[i][j])
            result.append(row)
        return Matrix(result)

    def __sub__(self, other):
        if self.rows != other.rows or self.cols != other.cols:
            raise ValueError("Матрицы должны быть одинаковой размерности.")

        result = []
        for i in range(self.rows):
            row = []
            for j in range(self.cols):
                row.append(self.data[i][j] - other.data[i][j])
            result.append(row)
        return Matrix(result)

    def __mul__(self, other):
        if isinstance(other, Matrix):
            if self.cols != other.rows:
                raise ValueError("Количество столбцов первой матрицы должно совпадать с количеством строк второй.")

            result = []
            for i in range(self.rows):
                row = []
                for j in range(other.cols):
                    value = 0
                    for k in range(self.cols):
                        value += self.data[i][k] * other.data[k][j]
                    row.append(value)
                result.append(row)
            return Matrix(result)

        if isinstance(other, (int, float)):
            result = []
            for i in range(self.rows):
                row = []
                for j in range(self.cols):
                    row.append(self.data[i][j] * other)
                result.append(row)
            return Matrix(result)

        raise TypeError("Можно умножать только матрицу на матрицу или на скаляр.")

    def transpose(self):
        result = []
        for j in range(self.cols):
            row = []
            for i in range(self.rows):
                row.append(self.data[i][j])
            result.append(row)
        return Matrix(result)


def ones_matrix(size):
    data = []
    for i in range(size):
        row = []
        for j in range(size):
            if i == j:
                row.append(1)
            else:
                row.append(0)
        data.append(row)
    return Matrix(data=data)


def average_vector(matrix):
    mu = Matrix(rows=matrix.cols, cols=1)
    for j in range(matrix.cols):
        for i in range(matrix.rows):
            mu.data[j][0] += matrix.data[i][j]
    mu = mu * (1 / matrix.rows)
    return mu


def centered_data_matrix(matrix, mu):
    B = Matrix(rows=matrix.rows, cols=matrix.cols)
    B = matrix - Matrix(rows=matrix.rows, cols=1, fill=1) * mu.transpose()
    return B


def covariance_matrix(B):
    n = B.rows
    C = (B.transpose() * B) * (1 / (n - 1))
    return C


def Givens_QR(matrix, EPS=EPS):
    m, n = matrix.rows, matrix.cols
    R = Matrix(data=[row[:] for row in matrix.data])
    Q = ones_matrix(m)

    for j in range(min(m, n)):
        for i in range(j + 1, m):
            a = R.data[j][j]
            b = R.data[i][j]

            if abs(b) < EPS:
                continue

            r = (a**2 + b**2) ** 0.5
            c = a / r
            s = b / r

            G = ones_matrix(m)
            G.data[j][j] = c
            G.data[j][i] = s
            G.data[i][j] = -s
            G.data[i][i] = c

            R = G * R
            Q = Q * G.transpose()

    return Q, R


def QR_iterations(matrix, EPS=EPS):
    n = matrix.rows
    RQ = Matrix(data=[row[:] for row in matrix.data])

    eigenvectors = ones_matrix(n)
    eigenvalues = []

    while True:
        count = 0
        for i in range(1, n):
            if abs(RQ.data[i][i - 1]) < EPS:
                count += 1

        if count == n - 1:
            break

        Q, R = Givens_QR(RQ, EPS=EPS)
        RQ = R * Q
        eigenvectors = eigenvectors * Q

    for i in range(n):
        eigenvalues.append(RQ.data[i][i])

    return eigenvalues, eigenvectors


def create_square_matrix(size, a, b):
    data = []
    for i in range(size):
        row = []
        for j in range(size):
            row.append(1 / (1 + a * i + b * j))
        data.append(row)
    return Matrix(data=data)

# Метод Гаусса с выбором главного элемента
def gaussian_method(matrix: Matrix, f: Matrix, EPS=EPS):

    n = matrix.rows
    A = Matrix(data=[row[:] for row in matrix.data])

    b = Matrix(data=[row[:] for row in f.data])

    # Пивотирование
    for k in range(n):
        pivot_row = k
        pivot_value = abs(A.data[k][k])

        for i in range(k + 1, n):
            current_value = abs(A.data[i][k])
            if current_value > pivot_value:
                pivot_value = current_value
                pivot_row = i

        if pivot_value < EPS:
            raise ValueError("Система не имеет единственного решения: ведущий элемент слишком мал.")

        if pivot_row != k:
            A.data[k], A.data[pivot_row] = A.data[pivot_row], A.data[k]
            b.data[k], b.data[pivot_row] = b.data[pivot_row], b.data[k]

        # Прямой ход
        for i in range(k + 1, n):
            factor = A.data[i][k] / A.data[k][k]
            A.data[i][k] = 0

            for j in range(k + 1, n):
                A.data[i][j] -= factor * A.data[k][j]

            b.data[i][0] -= factor * b.data[k][0]

    return A, b

# Обратная подстановка
def back_substitution(upper_matrix: Matrix, f: Matrix, EPS=EPS):

    n = upper_matrix.rows

    b = Matrix(data=[row[:] for row in f.data])

    for i in range(n - 1, -1, -1):
        diagonal = upper_matrix.data[i][i]
        if abs(diagonal) < EPS:
            raise ValueError("Обратная подстановка невозможна: нулевой диагональный элемент.")

        for j in range(i + 1, n):
            b.data[i][0] -= upper_matrix.data[i][j] * b.data[j][0]

        b.data[i][0] = b.data[i][0] / diagonal

    return b

# Решить методом Гаусса
def gaussian_solve(matrix: Matrix, f: Matrix, EPS=EPS):
    upper_matrix, transformed_rhs = gaussian_method(matrix, f, EPS=EPS)
    return back_substitution(upper_matrix, transformed_rhs, EPS=EPS)

# Решить методом QR-разложения
def QR_solve(matrix: Matrix, f: Matrix, EPS=EPS):

    b_matrix = Matrix(data=[row[:] for row in f.data])

    Q, R = Givens_QR(matrix, EPS=EPS)
    y = Q.transpose() * b_matrix
    return back_substitution(R, y, EPS=EPS)

# Извлечь столбец из матрицы
def column_vector(matrix: Matrix, col_index: int):
    return Matrix(data=[[matrix.data[i][col_index]] for i in range(matrix.rows)])

# Установить столбец в матрице
def set_column(matrix: Matrix, col_index: int, vector: Matrix):
    for i in range(matrix.rows):
        matrix.data[i][col_index] = vector.data[i][0]

# Скалярное произведение векторов
def scalar_multiply(left: Matrix, right: Matrix):
    value = 0
    for i in range(left.rows):
        value += left.data[i][0] * right.data[i][0]
    return value

# Создать диагональную матрицу
def diagonal_matrix(diagonal_values):
    size = len(diagonal_values)
    result = Matrix(rows=size, cols=size)
    for i in range(size):
        result.data[i][i] = diagonal_values[i]
    return result

# SVD разложение
def SVD_decomposition(matrix: Matrix, EPS=EPS):
    ata = matrix.transpose() * matrix
    eigenvalues, right_vectors = QR_iterations(ata, EPS=EPS)

    # Нахождение сингулярных чисел
    indexed_singular_values = []
    for i, eigenvalue in enumerate(eigenvalues):
        singular_value = abs(eigenvalue) ** 0.5
        indexed_singular_values.append((singular_value, i))
    # Сортировка сингулярных чисел по убыванию
    indexed_singular_values.sort(reverse=True, key=lambda item: item[0])

    singular_values = [item[0] for item in indexed_singular_values]
    print("Обусловленность:")
    print(max(singular_values) / min(singular_values) if min(singular_values) > 0 else float('inf'))
    V = Matrix(rows=right_vectors.rows, cols=right_vectors.cols)

    # Формирование матрицы V
    for new_col, (_, old_col) in enumerate(indexed_singular_values):
        vector = column_vector(right_vectors, old_col)
        vector_norm = norm(vector)
        if vector_norm > EPS:
            vector = vector * (1 / vector_norm)
        set_column(V, new_col, vector)

    # Ортонормирование векторов в V с помощью метода Гивенса
    V, _ = Givens_QR(V, EPS=EPS)

    # Формирование матрицы U
    U = Matrix(rows=matrix.rows, cols=matrix.cols)
    for col_index, singular_value in enumerate(singular_values):
        if singular_value <= EPS:
            continue

        right_vector = column_vector(V, col_index)
        left_vector = (matrix * right_vector) * (1 / singular_value)
        set_column(U, col_index, left_vector)

    # Формирование диагональной матрицы Sigma
    Sigma = diagonal_matrix(singular_values)
    return U, Sigma, V


# Урезание SVD разложения
def truncated_SVD_decomposition(matrix: Matrix, rank=None, EPS=EPS):
    U, Sigma, V = SVD_decomposition(matrix, EPS=EPS)
    singular_values = [Sigma.data[i][i] for i in range(min(Sigma.rows, Sigma.cols))]

    max_singular_value = singular_values[0]
    threshold = EPS * max(matrix.rows, matrix.cols) * max_singular_value

    effective_rank = 0
    for singular_value in singular_values:
        if singular_value > threshold:
            effective_rank += 1

    if rank is None:
        rank = effective_rank
    else:
        rank = max(0, min(rank, effective_rank))

    U_truncated = Matrix(rows=U.rows, cols=rank)
    V_truncated = Matrix(rows=V.rows, cols=rank)
    Sigma_truncated = Matrix(rows=rank, cols=rank)

    for col_index in range(rank):
        set_column(U_truncated, col_index, column_vector(U, col_index))
        set_column(V_truncated, col_index, column_vector(V, col_index))
        Sigma_truncated.data[col_index][col_index] = singular_values[col_index]

    return U_truncated, Sigma_truncated, V_truncated

# Решение с помощью SVD
def SVD_solve(matrix: Matrix, rhs: Matrix, rank=None, EPS=EPS):
    # Псевдообратная матрица
    U, Sigma, V = truncated_SVD_decomposition(matrix, rank=rank, EPS=EPS)
    sigma_plus = Matrix(rows=Sigma.rows, cols=Sigma.cols)

    for i in range(Sigma.rows):
        singular_value = Sigma.data[i][i]
        if singular_value > 0:
            sigma_plus.data[i][i] = 1 / singular_value

    pseudo_inverse = V * sigma_plus * U.transpose()
    return pseudo_inverse * rhs

# Нормирование вектора
def norm(vector: Matrix):
    return sum(row[0] ** 2 for row in vector.data) ** 0.5
