"""
mnist_logic.py - вся «логика» проекта в одном месте.

Здесь живёт ОДИН класс Network вместо десяти файлов network_*.py.
Чем одна сеть отличается от другой, задаётся параметрами конструктора:

    hidden   активация скрытого слоя:  "sigmoid" | "tanh"
    output   активация выходного слоя: "sigmoid" | "tanh" | "softmax"
    loss     функция ошибки:           "quadratic" | "cross_entropy"
    targets  метки при обучении:       "01" (0/1) | "pm1" (-1/1, только для tanh на выходе)
    dropout  доля отключаемых нейронов скрытого слоя при обучении (0.0 = выключен)

А то, что относится к ОБУЧЕНИЮ, задаётся в методе SGD:

    decay    затухание шага: eta_j = eta / (1 + decay * j)   (0 = шаг постоянный)
    lmbda    сила L2-регуляризации (0 = выключена)
    patience ранняя остановка по validation (None = выключена)
    epoch_callback  функция, которую вызывают после каждой эпохи (нужна для Optuna)

Какая «старая» сеть какому набору параметров соответствует:

    network_new.py          Network([784,N,10], hidden="sigmoid", output="sigmoid", loss="quadratic")  + decay=0
    network_tanh_new.py     Network(..., hidden="tanh", output="tanh", loss="quadratic")
    network_hybrid.py       Network(..., hidden="tanh", output="sigmoid", loss="quadratic")
    network_tanh_pm.py      Network(..., hidden="tanh", output="tanh", loss="quadratic", targets="pm1")
    network_softmax.py      Network(..., hidden="tanh", output="softmax", loss="quadratic" | "cross_entropy")
    network_softmax_do.py   то же + dropout=0.3
    network_softmax_L2.py   то же + SGD(..., lmbda=10)
    network_softmax_optuna  то же + SGD(..., decay=..., epoch_callback=...)

Данные (формат mnist_loader.load_data_wrapper, он остаётся без изменений):
    обучающие: [(x, y)], где x - вектор (784, 1), y - one-hot вектор (10, 1) из 0 и 1
    validation и test: [(x, цифра)]

Векторизация (расчёт мини-батча матрицами) пока НЕ добавлена: backprop, как и раньше,
считается по одному примеру. Это сделано специально, чтобы новый код давал те же числа,
что и старые файлы.
"""

import random
import time

import numpy as np


# ---------------------------------------------------------------------------
# Функции активации
# ---------------------------------------------------------------------------
def sigmoid(z):
    """Сигмоида: значения от 0 до 1."""
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    """Производная сигмоиды."""
    return sigmoid(z) * (1 - sigmoid(z))


def tanh(z):
    """Гиперболический тангенс: значения от -1 до 1."""
    return np.tanh(z)


def tanh_prime(z):
    """Производная tanh: 1 - tanh(z)^2."""
    return 1.0 - np.tanh(z) ** 2


def softmax(z):
    """Softmax по вектору z (со сдвигом на максимум для устойчивости)."""
    e = np.exp(z - np.max(z))
    return e / np.sum(e)


# имя -> (функция, её производная)
HIDDEN_ACTIVATIONS = {"sigmoid": (sigmoid, sigmoid_prime),
                      "tanh": (tanh, tanh_prime)}
# имя -> функция; производная нужна только не-softmax выходам
OUTPUT_ACTIVATIONS = {"sigmoid": sigmoid, "tanh": tanh, "softmax": softmax}
OUTPUT_PRIMES = {"sigmoid": sigmoid_prime, "tanh": tanh_prime}

# комбинации «выход + ошибка», для которых в проекте выведена формула ошибки выходного слоя
VALID_OUTPUT_LOSS = {("softmax", "cross_entropy"), ("softmax", "quadratic"),
                     ("sigmoid", "quadratic"), ("tanh", "quadratic")}


# ---------------------------------------------------------------------------
# Сеть
# ---------------------------------------------------------------------------
class Network(object):

    def __init__(self, sizes, hidden="tanh", output="softmax",
                 loss="cross_entropy", targets="01", dropout=0.0):
        """sizes - число нейронов по слоям, например [784, 100, 10].
        Веса: randn / sqrt(n_in) (без этого tanh насыщается и не учится),
        смещения: randn. Порядок вызовов np.random такой же, как в старых файлах,
        поэтому при том же seed начальные веса совпадают."""
        if hidden not in HIDDEN_ACTIVATIONS:
            raise ValueError("hidden должно быть одним из {}".format(sorted(HIDDEN_ACTIVATIONS)))
        if output not in OUTPUT_ACTIVATIONS:
            raise ValueError("output должно быть одним из {}".format(sorted(OUTPUT_ACTIVATIONS)))
        if (output, loss) not in VALID_OUTPUT_LOSS:
            raise ValueError("комбинация output={!r} + loss={!r} не реализована; доступны: {}".format(
                output, loss, sorted(VALID_OUTPUT_LOSS)))
        if targets not in ("01", "pm1"):
            raise ValueError("targets должно быть '01' или 'pm1'")
        if targets == "pm1" and output != "tanh":
            raise ValueError("метки -1/1 имеют смысл только при output='tanh' "
                             "(sigmoid и softmax не могут выдать -1)")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout должен быть в диапазоне [0, 1)")

        self.hidden, self.output, self.loss = hidden, output, loss
        self.targets, self.dropout = targets, dropout
        self.hidden_f, self.hidden_prime = HIDDEN_ACTIVATIONS[hidden]
        self.output_f = OUTPUT_ACTIVATIONS[output]
        self.output_prime = OUTPUT_PRIMES.get(output)      # для softmax не нужна

        self.num_layers = len(sizes)
        self.sizes = sizes
        self.biases = [np.random.randn(y, 1) for y in sizes[1:]]
        self.weights = [np.random.randn(y, x) / np.sqrt(x)
                        for x, y in zip(sizes[:-1], sizes[1:])]

    # ----- прямой проход -----
    def feedforward(self, a):
        """Выход сети для входа a (без dropout: на проверке работают все нейроны)."""
        last = len(self.weights) - 1
        for i, (b, w) in enumerate(zip(self.biases, self.weights)):
            z = np.dot(w, a) + b
            a = self.output_f(z) if i == last else self.hidden_f(z)
        return a

    # ----- обучение -----
    def SGD(self, training_data, epochs, mini_batch_size, eta,
            test_data=None, n_monitor=5000, decay=0.1, lmbda=0.0,
            patience=None, epoch_callback=None, verbose=True):
        """Мини-батч SGD.

        test_data - это VALIDATION (так исторически называется параметр; настоящий
        test в обучении не участвует и считается один раз после него).
        Возвращает history со списками по эпохам:
            train_cost, train_acc   - на фиксированной подвыборке train (n_monitor примеров)
            val_cost,   val_acc     - на validation (те же списки доступны под
                                       старыми именами test_cost / test_acc)
            epoch_time, eval_time   - секунды на обучение и на замеры
        """
        training_data = list(training_data)
        if self.targets == "pm1":
            # one-hot 0/1 из mnist_loader -> метки -1/1 (раньше это делалось в скрипте запуска)
            training_data = [(x, 2 * y - 1) for x, y in training_data]
        n = len(training_data)

        # Фиксированная подвыборка train для замеров (на всех 50 000 было бы долго)
        train_monitor = random.sample(training_data, min(n_monitor, n))

        if test_data:
            test_data = list(test_data)
        history = {"train_cost": [], "train_acc": [],
                   "val_cost": [], "val_acc": [],
                   "epoch_time": [], "eval_time": []}
        # старые имена ключей указывают на те же списки (чтобы старые скрипты работали)
        history["test_cost"] = history["val_cost"]
        history["test_acc"] = history["val_acc"]

        best_acc, best_epoch, wait = -1.0, 0, 0              # для ранней остановки
        best_weights, best_biases = None, None

        for j in range(epochs):
            t0 = time.perf_counter()                          # начало эпохи
            eta_j = eta / (1.0 + decay * j)                   # затухающий шаг (decay=0: шаг постоянный)
            random.shuffle(training_data)
            mini_batches = [training_data[k:k + mini_batch_size]
                            for k in range(0, n, mini_batch_size)]
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta_j, lmbda, n)
            t1 = time.perf_counter()                          # конец обучения, начало замеров

            history["train_cost"].append(self.cost(train_monitor, y_is_digit=False))
            history["train_acc"].append(self.accuracy(train_monitor, y_is_digit=False))
            if test_data:
                history["val_cost"].append(self.cost(test_data, y_is_digit=True))
                history["val_acc"].append(self.accuracy(test_data, y_is_digit=True))
            t2 = time.perf_counter()                          # конец замеров
            history["epoch_time"].append(t1 - t0)
            history["eval_time"].append(t2 - t1)

            if verbose:
                if test_data:
                    print("Epoch {} : validation acc {:.2f}%, validation cost {:.4f}, "
                          "epoch {:.1f} s (train {:.1f} + eval {:.1f})".format(
                              j, history["val_acc"][-1], history["val_cost"][-1],
                              t2 - t0, t1 - t0, t2 - t1), flush=True)
                else:
                    print("Epoch {} complete, epoch {:.1f} s".format(j, t2 - t0), flush=True)

            if epoch_callback is not None:                    # отчёт для Optuna (pruning)
                epoch_callback(j, history)

            if test_data and patience is not None:            # ранняя остановка по validation
                acc = history["val_acc"][-1]
                if acc > best_acc:
                    best_acc, best_epoch, wait = acc, j, 0
                    best_weights = [w.copy() for w in self.weights]
                    best_biases = [b.copy() for b in self.biases]
                else:
                    wait += 1
                    if wait >= patience:
                        if verbose:
                            print("Ранняя остановка на эпохе {}: лучшая эпоха {} ({:.2f}%)".format(
                                j, best_epoch, best_acc))
                        break

        if best_weights is not None:                          # вернуть веса лучшей эпохи
            self.weights, self.biases = best_weights, best_biases
            history["best_epoch"] = best_epoch
        return history

    def update_mini_batch(self, mini_batch, eta_j, lmbda=0.0, n=1):
        """Один шаг градиентного спуска по мини-батчу.
        L2 (weight decay): веса перед шагом умножаются на (1 - eta_j*lmbda/n);
        смещения не регуляризуются. При lmbda=0 множитель равен 1."""
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        for x, y in mini_batch:
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)
            nabla_b = [nb + dnb for nb, dnb in zip(nabla_b, delta_nabla_b)]
            nabla_w = [nw + dnw for nw, dnw in zip(nabla_w, delta_nabla_w)]
        self.weights = [(1 - eta_j * (lmbda / n)) * w - (eta_j / len(mini_batch)) * nw
                        for w, nw in zip(self.weights, nabla_w)]
        self.biases = [b - (eta_j / len(mini_batch)) * nb
                       for b, nb in zip(self.biases, nabla_b)]

    def backprop(self, x, y):
        """Градиенты (nabla_b, nabla_w) для одного примера (x, y).
        y - вектор в той кодировке, которая задана targets ('01' или 'pm1')."""
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        # прямой проход: запоминаем z (до активации), активации и маски dropout
        activation = x
        activations = [x]
        zs = []
        masks = []
        last = len(self.weights) - 1
        for i, (b, w) in enumerate(zip(self.biases, self.weights)):
            z = np.dot(w, activation) + b
            zs.append(z)
            if i == last:
                activation = self.output_f(z)
                masks.append(None)
            else:
                activation = self.hidden_f(z)
                if self.dropout > 0:
                    keep = 1.0 - self.dropout
                    mask = (np.random.rand(*activation.shape) < keep) / keep   # inverted dropout
                    activation = activation * mask
                    masks.append(mask)
                else:
                    masks.append(None)
            activations.append(activation)

        # обратный проход: ошибка выходного слоя зависит от пары (выход, ошибка)
        delta = self.output_delta(activations[-1], zs[-1], y)
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta, activations[-2].transpose())
        # l = 1 - последний слой, l = 2 - предпоследний и т.д. (как в книге Нильсена)
        for l in range(2, self.num_layers):
            z = zs[-l]
            sp = self.hidden_prime(z)
            delta = np.dot(self.weights[-l + 1].transpose(), delta) * sp
            if masks[-l] is not None:
                delta = delta * masks[-l]
            nabla_b[-l] = delta
            nabla_w[-l] = np.dot(delta, activations[-l - 1].transpose())
        return (nabla_b, nabla_w)

    def output_delta(self, a, z, y):
        """Ошибка выходного слоя dC/dz."""
        if self.output == "softmax":
            if self.loss == "cross_entropy":
                return a - y                                  # softmax + кросс-энтропия: сокращается до a - y
            g = self.cost_derivative(a, y)                    # dC/da для квадратичной ошибки
            return a * (g - np.sum(a * g))                    # умножение на якобиан softmax
        return self.cost_derivative(a, y) * self.output_prime(z)   # sigmoid / tanh + квадратичная

    def cost_derivative(self, output_activations, y):
        """dC/da для квадратичной ошибки: a - y."""
        return output_activations - y

    # ----- оценка качества -----
    def cost(self, data, y_is_digit):
        """Средняя ошибка по data (вид ошибки задан self.loss).
        y_is_digit=True:  y - цифра (validation/test), переводим в вектор нужной кодировки.
        y_is_digit=False: y уже вектор в кодировке сети (как в обучающих данных)."""
        total = 0.0
        for x, y in data:
            a = self.feedforward(x)
            if y_is_digit:
                e = -np.ones_like(a) if self.targets == "pm1" else np.zeros_like(a)
                e[y] = 1.0
                y = e
            if self.loss == "cross_entropy":
                total += -np.sum(y * np.log(a + 1e-12))
            else:
                total += 0.5 * np.sum((a - y) ** 2)
        return total / len(data)

    def accuracy(self, data, y_is_digit):
        """Доля правильных ответов, %."""
        correct = 0
        for x, y in data:
            pred = np.argmax(self.feedforward(x))
            true = y if y_is_digit else np.argmax(y)
            correct += int(pred == true)
        return 100.0 * correct / len(data)

    def evaluate(self, test_data):
        """Число правильных ответов (данные: [(x, цифра)]). Оставлено из книги Нильсена."""
        return sum(int(np.argmax(self.feedforward(x)) == y) for x, y in test_data)

    def predict(self, data):
        """Предсказанные цифры для data = [(x, ...)]."""
        return np.array([np.argmax(self.feedforward(x)) for x, _ in data])


# ---------------------------------------------------------------------------
# Итоги на test (считаются один раз после обучения)
# ---------------------------------------------------------------------------
def report_on_test(net, data):
    """data = [(x, цифра)]. Возвращает точность, число ошибок, 95%-й интервал
    (в п.п.), точность по цифрам и confusion matrix (строки - истинная цифра,
    столбцы - предсказание)."""
    preds = net.predict(data)
    true = np.array([y for _, y in data])
    conf = np.zeros((10, 10), dtype=int)
    for t, p in zip(true, preds):
        conf[t, p] += 1
    n = len(true)
    acc = np.mean(preds == true)
    return {"acc": 100 * float(acc),
            "errors": int((preds != true).sum()),
            "ci95": 196 * float(np.sqrt(acc * (1 - acc) / n)),   # доверительный интервал, п.п.
            "per_class": 100 * np.diag(conf) / np.maximum(conf.sum(axis=1), 1),
            "conf": conf}