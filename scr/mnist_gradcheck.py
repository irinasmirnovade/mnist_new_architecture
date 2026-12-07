"""
mnist_gradcheck.py - проверка backprop численным градиентом для ВСЕХ комбинаций
сети из mnist_logic.py (активации скрытого и выходного слоя, функция ошибки, метки).

Идея: производную ошибки по каждому весу можно найти двумя способами -
аналитически (backprop) и «в лоб» (C(w+eps) - C(w-eps)) / (2*eps).
Если формулы в backprop верны, расхождение будет порядка 1e-9..1e-10.

Запуск:  python mnist_gradcheck.py
"""
import itertools

import numpy as np

import mnist_logic

TOLERANCE = 1e-6      # допустимое расхождение


def check(hidden, output, loss, targets):
    np.random.seed(0)
    net = mnist_logic.Network([8, 5, 3], hidden=hidden, output=output,
                              loss=loss, targets=targets)
    x = np.random.randn(8, 1)
    y = (-np.ones((3, 1)) if targets == "pm1" else np.zeros((3, 1)))
    y[1] = 1.0                                           # правильный класс - 1
    nabla_b, nabla_w = net.backprop(x, y)

    def C():
        return net.cost([(x, y)], y_is_digit=False)

    eps, worst = 1e-6, 0.0
    for layer in range(2):
        for arr, grad in ((net.weights[layer], nabla_w[layer]),
                          (net.biases[layer], nabla_b[layer])):
            for idx in np.ndindex(arr.shape):
                old = arr[idx]
                arr[idx] = old + eps
                c1 = C()
                arr[idx] = old - eps
                c2 = C()
                arr[idx] = old
                worst = max(worst, abs((c1 - c2) / (2 * eps) - grad[idx]))
    return worst


def main():
    combos = [(h, o, l, "01") for h in ("sigmoid", "tanh")
              for o, l in sorted(mnist_logic.VALID_OUTPUT_LOSS)]
    combos.append(("tanh", "tanh", "quadratic", "pm1"))     # tanh с метками -1/1
    print("{:<8} {:<8} {:<14} {:<8} {:>12}".format(
        "hidden", "output", "loss", "targets", "расхождение"))
    bad = 0
    for hidden, output, loss, targets in combos:
        worst = check(hidden, output, loss, targets)
        flag = "ok" if worst < TOLERANCE else "ОШИБКА"
        bad += worst >= TOLERANCE
        print("{:<8} {:<8} {:<14} {:<8} {:>12.1e}  {}".format(
            hidden, output, loss, targets, worst, flag))
    print("\nВсе комбинации верны." if bad == 0 else "\nЕсть ошибки: {}".format(bad))


if __name__ == "__main__":
    main()