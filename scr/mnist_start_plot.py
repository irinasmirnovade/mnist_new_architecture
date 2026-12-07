"""
mnist_start_plot.py - запуск экспериментов, итоговые таблицы, графики и confusion matrix.

Заменяет скрипты plot_compare*.py, plot_compare_L2.py, plot_seeds.py и запуск лучшей
конфигурации Optuna. Сами сети - в mnist_logic.py, данные - в mnist_loader.py.

Запуск:   python mnist_start_plot.py [эксперимент] [параметры]

Эксперименты (набор сетей, который сравниваем):
    six      шесть сетей: sigmoid, tanh, hybrid, tanh_pm, softmax_mse, softmax_ce (30 нейронов)
    best     лучшая конфигурация Optuna (200 нейронов, батч 10, eta 0.152, decay 0.103)
    l2       «best» без L2 и с L2 при lmbda = 10, 30, 100
    dropout  «best» без dropout и с dropout 0.2, 0.3, 0.5
    batch    softmax_ce с мини-батчем 10, 20, 40 (100 нейронов, eta 0.05)

Параметры (все необязательные):
    --epochs N      число эпох (по умолчанию 30)
    --hidden N      число скрытых нейронов (по умолчанию - как задано в эксперименте)
    --batch N       размер мини-батча (по умолчанию - как задано в эксперименте)
    --seeds N       сколько seed (1..N) прогнать; при N > 1 считается среднее ± std
    --workers N     сколько процессов запускать параллельно (1 = по очереди)
    --no-show       не открывать окна с графиками, только сохранить файлы
    --from-json F   не обучать, а нарисовать графики из сохранённого файла результатов

Примеры:
    python mnist_start_plot.py six --epochs 30
    python mnist_start_plot.py best --seeds 3 --workers 3
    python mnist_start_plot.py l2 --seeds 3 --workers 4 --no-show
    python mnist_start_plot.py six --from-json six_results.json

Что сохраняется (префикс = имя эксперимента):
    <имя>_results.json      все результаты (по ним можно перерисовать графики без обучения)
    <имя>_curves.png        кривые точности, разрыв train-validation, ошибка
    <имя>_confusion.png/pdf confusion matrix на test для всех сетей на одном листе
    <имя>_seeds.png         test по каждому seed (только если --seeds > 1)
"""
import os
# матрицы маленькие: потоки BLAS только мешают при параллельном запуске
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import random

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import mnist_loader
import mnist_logic


# ---------------------------------------------------------------------------
# 1. Цвета и описание экспериментов
# ---------------------------------------------------------------------------
# Цвета линий: 8 оттенков в фиксированном порядке. Набор проверен на различимость при
# дальтонизме (прежние tab:-цвета: зелёный и оранжевый почти не отличались).
# Цвет закреплён за сетью: он не меняется от эксперимента к эксперименту.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def model(name, color, hidden="tanh", output="softmax", loss="cross_entropy",
          targets="01", eta=0.05, decay=0.1, lmbda=0.0, dropout=0.0,
          n_hidden=None, batch=None):
    """Описание одной сети. n_hidden и batch = None означает «взять из эксперимента»."""
    return {"name": name, "color": color, "hidden": hidden, "output": output,
            "loss": loss, "targets": targets, "eta": eta, "decay": decay,
            "lmbda": lmbda, "dropout": dropout, "n_hidden": n_hidden, "batch": batch}


# лучшая конфигурация Optuna (35 проб по 15 эпох)
BEST = dict(eta=0.152, decay=0.103)

EXPERIMENTS = {
    "six": {
        "title": "Шесть сетей: активации и функции ошибки",
        "n_hidden": 30, "batch": 10,
        "models": [
            # sigmoid в старых файлах учился с постоянным шагом -> decay=0
            model("sigmoid", PALETTE[0], hidden="sigmoid", output="sigmoid",
                  loss="quadratic", eta=3.0, decay=0.0),
            model("tanh", PALETTE[1], output="tanh", loss="quadratic", eta=0.1),
            model("hybrid", PALETTE[2], output="sigmoid", loss="quadratic", eta=0.3),
            model("tanh_pm", PALETTE[3], output="tanh", loss="quadratic",
                  targets="pm1", eta=0.1),
            model("softmax_mse", PALETTE[4], loss="quadratic", eta=0.5),
            model("softmax_ce", PALETTE[5], loss="cross_entropy", eta=0.05),
        ],
    },
    "best": {
        "title": "Лучшая конфигурация Optuna",
        "n_hidden": 200, "batch": 10,
        "models": [model("best (Optuna)", PALETTE[5], **BEST)],
    },
    "l2": {
        "title": "L2-регуляризация (лучшая конфигурация Optuna)",
        "n_hidden": 200, "batch": 10,
        "models": [
            model("без L2", PALETTE[0], **BEST),
            model("L2 λ=10", PALETTE[1], lmbda=10.0, **BEST),
            model("L2 λ=30", PALETTE[2], lmbda=30.0, **BEST),
            model("L2 λ=100", PALETTE[3], lmbda=100.0, **BEST),
        ],
    },
    "dropout": {
        "title": "Dropout (лучшая конфигурация Optuna)",
        "n_hidden": 200, "batch": 10,
        "models": [
            model("без dropout", PALETTE[0], **BEST),
            model("dropout 0.2", PALETTE[1], dropout=0.2, **BEST),
            model("dropout 0.3", PALETTE[2], dropout=0.3, **BEST),
            model("dropout 0.5", PALETTE[3], dropout=0.5, **BEST),
        ],
    },
    "batch": {
        "title": "Размер мини-батча (softmax + кросс-энтропия)",
        "n_hidden": 100, "batch": 10,
        "models": [
            model("батч 10", PALETTE[0], eta=0.05, batch=10),
            model("батч 20", PALETTE[1], eta=0.05, batch=20),
            model("батч 40", PALETTE[2], eta=0.05, batch=40),
        ],
    },
}


# ---------------------------------------------------------------------------
# 2. Обучение одной сети (эта функция выполняется в отдельном процессе)
# ---------------------------------------------------------------------------
_DATA = {}      # данные загружаются один раз на процесс


def get_data():
    if not _DATA:
        train, val, test = mnist_loader.load_data_wrapper()
        _DATA["train"], _DATA["val"], _DATA["test"] = list(train), list(val), list(test)
    return _DATA


def run_job(job):
    """Обучает одну сеть с одним seed и один раз считает test."""
    cfg, seed = job["cfg"], job["seed"]
    n_hidden = cfg["n_hidden"] or job["n_hidden"]
    batch = cfg["batch"] or job["batch"]
    data = get_data()

    random.seed(seed)           # seed фиксирует начальные веса и порядок примеров;
    np.random.seed(seed)        # задаётся ДО создания сети
    net = mnist_logic.Network([784, n_hidden, 10], hidden=cfg["hidden"],
                              output=cfg["output"], loss=cfg["loss"],
                              targets=cfg["targets"], dropout=cfg["dropout"])
    if job["verbose"]:
        print("=== {} (seed {}, {} нейронов, батч {}, eta {}) ===".format(
            cfg["name"], seed, n_hidden, batch, cfg["eta"]), flush=True)
    history = net.SGD(data["train"], job["epochs"], batch, cfg["eta"],
                      test_data=data["val"], decay=cfg["decay"],
                      lmbda=cfg["lmbda"], verbose=job["verbose"])
    rep = mnist_logic.report_on_test(net, data["test"])      # test - один раз, после обучения

    res = {"name": cfg["name"], "seed": seed, "n_hidden": n_hidden, "batch": batch,
           "val_acc": history["val_acc"], "val_cost": history["val_cost"],
           "train_acc": history["train_acc"], "train_cost": history["train_cost"],
           "epoch_time": history["epoch_time"], "eval_time": history["eval_time"],
           "test_acc": rep["acc"], "test_errors": rep["errors"], "test_ci95": rep["ci95"],
           "per_class": [float(v) for v in rep["per_class"]],
           "conf": rep["conf"].tolist()}
    print("[{:<14} seed={}] validation {:.2f}%  test {:.2f}%  train {:.2f}%".format(
        cfg["name"], seed, res["val_acc"][-1], res["test_acc"], res["train_acc"][-1]),
        flush=True)
    return res


def run_all(exp_name, epochs, n_hidden, batch, seeds, workers):
    exp = EXPERIMENTS[exp_name]
    jobs = [{"cfg": cfg, "seed": seed, "epochs": epochs, "n_hidden": n_hidden,
             "batch": batch, "verbose": workers == 1}
            for seed in seeds for cfg in exp["models"]]
    print("Эксперимент: {} | эпох: {} | seed: {} | процессов: {} | прогонов: {}".format(
        exp_name, epochs, seeds, workers, len(jobs)), flush=True)
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_job, jobs))
    else:
        results = [run_job(j) for j in jobs]
    return {"experiment": exp_name, "title": exp["title"], "epochs": epochs,
            "seeds": seeds, "workers": workers, "models": exp["models"],
            "results": results}


# ---------------------------------------------------------------------------
# 3. Итоговые таблицы
# ---------------------------------------------------------------------------
def mean_std(values):
    v = np.array(values, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def group_by_model(payload):
    return {m["name"]: sorted((r for r in payload["results"] if r["name"] == m["name"]),
                              key=lambda r: r["seed"])
            for m in payload["models"]}


def print_summary(payload, by):
    multi = len(payload["seeds"]) > 1

    def fmt(values):
        m, s = mean_std(values)
        return "{:.2f} ± {:.2f}".format(m, s) if multi else "{:.2f}".format(m)

    print("\n=== ИТОГ: последняя эпоха{} ===".format(
        ", среднее ± std по seed {}".format(payload["seeds"]) if multi else ""))
    print("{:<15}{:>7}{:>6}{:>7}  {:>14}{:>14}{:>14}{:>14}".format(
        "сеть", "нейр.", "батч", "eta", "validation, %", "test, %", "train, %", "разрыв, п.п."))
    for m in payload["models"]:
        rs = by[m["name"]]
        print("{:<15}{:>7}{:>6}{:>7}  {:>14}{:>14}{:>14}{:>14}".format(
            m["name"], rs[0]["n_hidden"], rs[0]["batch"], m["eta"],
            fmt([r["val_acc"][-1] for r in rs]),
            fmt([r["test_acc"] for r in rs]),
            fmt([r["train_acc"][-1] for r in rs]),
            fmt([r["train_acc"][-1] - r["val_acc"][-1] for r in rs])))

    print("\n=== TEST ===")
    for m in payload["models"]:
        rs = by[m["name"]]
        if multi:
            mean, std = mean_std([r["test_acc"] for r in rs])
            print("{:<15}{:.2f}% ± {:.2f} (std между seed);  по seed: {}".format(
                m["name"], mean, std, "  ".join("{:.2f}".format(r["test_acc"]) for r in rs)))
        else:
            r = rs[0]
            print("{:<15}{:.2f}% ± {:.2f} (95% интервал);  ошибок {}".format(
                m["name"], r["test_acc"], r["test_ci95"], r["test_errors"]))

    print("\n=== ВРЕМЯ НА ЭПОХУ (медиана, секунды){} ===".format(
        "; при параллельном запуске значения завышены" if payload["workers"] > 1 else ""))
    for m in payload["models"]:
        rs = by[m["name"]]
        print("{:<15}обучение {:.1f}   замеры {:.1f}".format(
            m["name"],
            np.median([t for r in rs for t in r["epoch_time"]]),
            np.median([t for r in rs for t in r["eval_time"]])))


# ---------------------------------------------------------------------------
# 4. Графики
# ---------------------------------------------------------------------------
def style_handles(models, with_styles=True):
    handles = [Line2D([0], [0], color=m["color"], lw=2, label=m["name"]) for m in models]
    if with_styles:
        handles += [Line2D([0], [0], color="0.4", lw=1.8, label="validation (сплошная)"),
                    Line2D([0], [0], color="0.4", lw=1.8, ls="--", label="train (пунктир)")]
    return handles


def plot_curves(payload, by, prefix):
    """Кривые по эпохам. При нескольких seed: линия = среднее, полоса = ± std (validation)."""
    models = payload["models"]
    quad = [m for m in models if m["loss"] == "quadratic"]
    ce = [m for m in models if m["loss"] == "cross_entropy"]
    panels = ["acc", "gap"] + (["quad"] if quad else []) + (["ce"] if ce else [])
    nrows = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(14, 5.2 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(panels):]:
        ax.axis("off")

    def series(name, key):
        return np.array([r[key] for r in by[name]])        # строки - seed, столбцы - эпохи

    def draw(ax, arr, color, style="-", scale=1.0, band=True):
        x = np.arange(1, arr.shape[1] + 1)
        mean = arr.mean(axis=0) * scale
        ax.plot(x, mean, color=color, ls=style, lw=1.8)
        if band and arr.shape[0] > 1:
            std = arr.std(axis=0, ddof=1) * scale
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, lw=0)

    for ax, kind in zip(axes, panels):
        if kind == "acc":
            for m in models:
                draw(ax, series(m["name"], "val_acc"), m["color"])
                draw(ax, series(m["name"], "train_acc"), m["color"], "--", band=False)
            ax.set_title("Точность по эпохам")
            ax.set_ylabel("Точность, %")
            ax.legend(handles=style_handles(models), fontsize=8)
        elif kind == "gap":
            for m in models:
                gap = series(m["name"], "train_acc") - series(m["name"], "val_acc")
                draw(ax, gap, m["color"])
            ax.set_title("Разрыв train − validation (чем больше, тем сильнее переобучение)")
            ax.set_ylabel("п.п.")
            ax.legend(handles=style_handles(models, with_styles=False), fontsize=8)
        else:
            group = quad if kind == "quad" else ce
            for m in group:
                scale = 0.25 if m["targets"] == "pm1" else 1.0   # у tanh_pm цели -1/1: ошибка в 4 раза больше
                draw(ax, series(m["name"], "val_cost"), m["color"], scale=scale)
                draw(ax, series(m["name"], "train_cost"), m["color"], "--", scale=scale, band=False)
            if kind == "quad":
                note = " (tanh_pm: ÷4)" if any(m["targets"] == "pm1" for m in group) else ""
                ax.set_title("Квадратичная ошибка" + note)
            else:
                ax.set_title("Кросс-энтропия")
            ax.set_ylabel("Средняя ошибка")
            ax.legend(handles=style_handles(group), fontsize=8)
        ax.set_xlabel("Эпоха")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # только целые номера эпох
        ax.grid(alpha=0.3)

    fig.suptitle("{}  (seed: {})".format(payload["title"], payload["seeds"]), fontsize=13)
    fig.tight_layout()
    fig.savefig(prefix + "_curves.png", dpi=150)
    return fig


def plot_confusion(payload, by, prefix):
    """Confusion matrix на test для всех сетей на одном листе (первый seed)."""
    models = payload["models"]
    seed0 = payload["seeds"][0]
    confs = {m["name"]: next(r for r in by[m["name"]] if r["seed"] == seed0)
             for m in models}
    vmax = max(1, max(np.max(np.array(r["conf"]) - np.diag(np.diag(np.array(r["conf"]))))
                      for r in confs.values()))
    ncols = 2 if len(models) == 4 else min(3, len(models))
    nrows = -(-len(models) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 5.9 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(models):]:
        ax.axis("off")
    for ax, m in zip(axes, models):
        r = confs[m["name"]]
        conf = np.array(r["conf"])
        shown = conf.copy()
        np.fill_diagonal(shown, 0)           # цвет показывает только ошибки; диагональ белая
        ax.imshow(shown, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(10):
            for j in range(10):
                col = "white" if shown[i, j] > 0.6 * vmax else "black"
                ax.text(j, i, str(conf[i, j]), ha="center", va="center", fontsize=8, color=col)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xlabel("Предсказанная цифра")
        ax.set_ylabel("Истинная цифра")
        ax.set_title("{}: {:.2f}%, ошибок {}".format(m["name"], r["test_acc"], r["test_errors"]))
    fig.suptitle("Confusion matrix на test, seed {} "
                 "(цвет - число ошибок, диагональ - верные ответы)".format(seed0), fontsize=13)
    fig.tight_layout()
    fig.savefig(prefix + "_confusion.png", dpi=200)
    fig.savefig(prefix + "_confusion.pdf")        # для печати
    return fig


def plot_seeds(payload, by, prefix):
    """Test для каждого seed: точки - отдельные seed, маркер с усами - среднее ± std."""
    models = payload["models"]
    fig, ax = plt.subplots(figsize=(1.6 * len(models) + 4, 5.5))
    for k, m in enumerate(models):
        pts = [r["test_acc"] for r in by[m["name"]]]
        mean, std = mean_std(pts)
        ax.scatter([k] * len(pts), pts, color=m["color"], alpha=0.5, s=28)
        ax.errorbar(k, mean, yerr=std, fmt="o", color=m["color"], capsize=6, markersize=8)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m["name"] for m in models], rotation=20)
    ax.set_ylabel("Точность на test, %")
    ax.set_title("Test: среднее ± std по seed (точки - отдельные seed)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(prefix + "_seeds.png", dpi=150)
    return fig


# ---------------------------------------------------------------------------
# 5. Точка входа
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("experiment", nargs="?", default="six", choices=sorted(EXPERIMENTS))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--from-json", default=None)
    args = parser.parse_args()

    if args.from_json:
        with open(args.from_json, encoding="utf-8") as f:
            payload = json.load(f)
        prefix = payload["experiment"]
    else:
        exp = EXPERIMENTS[args.experiment]
        payload = run_all(args.experiment, args.epochs,
                          args.hidden or exp["n_hidden"], args.batch or exp["batch"],
                          list(range(1, args.seeds + 1)), args.workers)
        prefix = args.experiment
        with open(prefix + "_results.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)

    by = group_by_model(payload)
    print_summary(payload, by)

    plot_curves(payload, by, prefix)
    plot_confusion(payload, by, prefix)
    if len(payload["seeds"]) > 1:
        plot_seeds(payload, by, prefix)
    print("\nСохранено: {0}_results.json, {0}_curves.png, {0}_confusion.png/pdf{1}".format(
        prefix, ", {}_seeds.png".format(prefix) if len(payload["seeds"]) > 1 else ""))

    if args.no_show:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":      # защита обязательна для параллельного запуска в Windows
    main()