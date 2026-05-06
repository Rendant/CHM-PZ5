import Matrix

def main():
    N = 20
    matrix = Matrix.create_square_matrix(N, 1.725, 2.163)
    x = Matrix.Matrix(data=[[1] for _ in range(N)])

    f = matrix * x

    gauss = Matrix.gaussian_solve(matrix, f)
    qr = Matrix.QR_solve(matrix, f)
    svd = Matrix.SVD_solve(matrix, f, rank=6)
    delta_g = Matrix.norm(gauss - x)/Matrix.norm(x)
    delta_qr = Matrix.norm(qr - x)/Matrix.norm(x)
    delta_svd = Matrix.norm(svd - x)/Matrix.norm(x)
    print(f"Delta (Gaussian): {delta_g}")
    print(f"Delta (QR): {delta_qr}")
    print(f"Delta (SVD): {delta_svd}")

    
if __name__ == "__main__":
    main()
