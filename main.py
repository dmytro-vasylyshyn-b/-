import numpy as np


def target_function(x):
    #4x1^2 + 4x1 + x2^2 - 8x2 + 5
    return 4 * x[0] ** 2 + 4 * x[0] + x[1] ** 2 - 8 * x[1] + 5


def constraint_eq(x):
    return 2 * x[0] - x[1] - 6

def analytical_gradient(x, r):
    x1, x2 = x[0], x[1]
    h_val = constraint_eq(x)

    # похідна по x1: (8x1 + 4) + r * 2 * h_val * (2)
    grad_x1 = (8 * x1 + 4) + 4 * r * h_val

    # похідна по x2: (2x2 - 8) + r * 2 * h_val * (-1)
    grad_x2 = (2 * x2 - 8) - 2 * r * h_val

    return np.array([grad_x1, grad_x2])


def analytical_hessian(x, r):
    h11 = 8 + 8 * r
    h22 = 2 + 2 * r
    h12 = -4 * r
    h21 = -4 * r

    return np.array([[h11, h12], [h21, h22]])


def newton_step(x, r):
    grad = analytical_gradient(x, r)
    hess = analytical_hessian(x, r)

    try:
        step = np.linalg.solve(hess, grad)
    except np.linalg.LinAlgError:
        step = 0.01 * grad

    return x - step


def minimize_unconstrained(x0, r, tol=1e-6, max_iter=100):

    x = x0.copy()
    for i in range(max_iter):
        x_prev = x.copy()
        x = newton_step(x, r)

        if np.linalg.norm(x - x_prev) < tol:
            break
    return x


def solve_penalty_method_analytical(start_x):
    x = np.array(start_x, dtype=float)
    r = 1.0  # початковий штраф
    beta = 10.0  # множник збільшення штрафу
    epsilon = 1e-5  # точність зовнішнього циклу

    print(f"{'Iter':<5} | {'Penalty (r)':<12} | {'x1':<10} | {'x2':<10} | {'Constraint Val':<15}")
    print("-" * 65)

    for k in range(15): # 15 ітерацій підвищення штрафу
        x_prev = x.copy()

        x = minimize_unconstrained(x, r)

        cons_val = constraint_eq(x)
        print(f"{k:<5} | {r:<12.1f} | {x[0]:<10.5f} | {x[1]:<10.5f} | {cons_val:<15.5f}")

        if np.linalg.norm(x - x_prev) < epsilon and abs(cons_val) < epsilon:
            print("-" * 65)
            print("Збіжність досягнуто.")
            break

        r *= beta

    return x


start_point = [0.0, 0.0]  # пчаткове наближення

print("Розв'язання методом штрафних функцій (Аналітичний Ньютон):")
solution = solve_penalty_method_analytical(start_point)

print(f"\nОптимальна точка: x1 = {solution[0]:.6f}, x2 = {solution[1]:.6f}")
print(f"Значення функції: f(x) = {target_function(solution):.6f}")
print(f"Нев'язка обмеження (має бути 0): {constraint_eq(solution):.6f}")

print(f"\n[Контроль] Точний розв'язок: x1 = 2.25, x2 = -1.5")