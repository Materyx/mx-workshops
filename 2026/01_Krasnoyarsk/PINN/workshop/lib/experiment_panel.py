"""Блок «Эксперимент» для workshop-ноутбуков (ipywidgets).

Вызывается в конце ноутбука после определения loss_* / analytical.
Лучше всего работает в JupyterLab / Classic Notebook в браузере.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import clear_output

from .workshop_common import MLP, MLP2D, set_seed

RMSE_GOAL = 0.05
MAX_ATTEMPTS = 10


def _slider(desc: str, value: float, min_v: float, max_v: float, step: float) -> widgets.FloatSlider:
    return widgets.FloatSlider(
        value=value,
        min=min_v,
        max=max_v,
        step=step,
        description=desc,
        continuous_update=False,
        style={"description_width": "130px"},
        layout=widgets.Layout(width="420px"),
    )


def _int_slider(desc: str, value: int, min_v: int, max_v: int, step: int = 1) -> widgets.IntSlider:
    return widgets.IntSlider(
        value=value,
        min=min_v,
        max=max_v,
        step=step,
        description=desc,
        continuous_update=False,
        style={"description_width": "130px"},
        layout=widgets.Layout(width="420px"),
    )


@dataclass
class AttemptLog:
    n: int = 0
    best_rmse: float = float("inf")
    history: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Train helpers
# ---------------------------------------------------------------------------


def train_1d(
    *,
    t_data: np.ndarray,
    y_data: np.ndarray,
    t_min: float,
    t_max: float,
    analytical: Callable[[np.ndarray], np.ndarray],
    loss_data_fn: Callable,
    loss_physics_fn: Callable,
    loss_ic_fn: Callable,
    lambda_data: float,
    lambda_phys: float,
    lambda_ic: float,
    n_epochs: int,
    lr: float,
    seed: int = 42,
    loss_callback: Callable[[int, float], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, list[float]]:
    set_seed(seed)
    model = MLP(n_hidden=32)
    t_tensor = torch.tensor(t_data, dtype=torch.float32).view(-1, 1)
    y_tensor = torch.tensor(y_data, dtype=torch.float32).view(-1, 1)
    t_phys = torch.linspace(t_min, t_max, 100).view(-1, 1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses: list[float] = []

    model.train()
    for epoch in range(n_epochs):
        opt.zero_grad()
        l_d = loss_data_fn(model, t_tensor, y_tensor)
        l_p = loss_physics_fn(model, t_phys)
        l_i = loss_ic_fn(model)
        loss = lambda_data * l_d + lambda_phys * l_p + lambda_ic * l_i
        loss.backward()
        opt.step()
        lv = float(loss.item())
        losses.append(lv)
        if loss_callback is not None and (epoch + 1) % max(1, n_epochs // 40) == 0:
            loss_callback(epoch + 1, lv)

    model.eval()
    t_grid = np.linspace(t_min, t_max, 200)
    with torch.no_grad():
        y_pred = model(torch.tensor(t_grid, dtype=torch.float32).view(-1, 1)).numpy().ravel()
    y_true = np.asarray(analytical(t_grid), dtype=np.float64)
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    return t_grid, y_true, y_pred, rmse, losses


def train_2d(
    *,
    x_data: np.ndarray,
    y_data: np.ndarray,
    c_data: np.ndarray,
    analytical: Callable,
    loss_data_fn: Callable,
    loss_physics_fn: Callable,
    loss_bc_fn: Callable,
    lambda_data: float,
    lambda_phys: float,
    lambda_bc: float,
    n_epochs: int,
    lr: float,
    seed: int = 42,
    loss_callback: Callable[[int, float], None] | None = None,
    n_bc: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, list[float]]:
    set_seed(seed)
    model = MLP2D(n_hidden=64)
    xy = torch.tensor(np.stack([x_data, y_data], axis=1), dtype=torch.float32)
    c = torch.tensor(c_data, dtype=torch.float32).view(-1, 1)

    s = torch.linspace(0.0, 1.0, n_bc)
    z0 = torch.zeros_like(s)
    z1 = torch.ones_like(s)
    xy_bc = torch.stack(
        [
            torch.cat([s, s, z0, z1]),
            torch.cat([z0, z1, s, s]),
        ],
        dim=1,
    )

    n_phys = 400
    xy_phys = torch.rand(n_phys, 2)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses: list[float] = []

    model.train()
    for epoch in range(n_epochs):
        opt.zero_grad()
        l_d = loss_data_fn(model, xy, c)
        l_p = loss_physics_fn(model, xy_phys)
        l_b = loss_bc_fn(model, xy_bc)
        loss = lambda_data * l_d + lambda_phys * l_p + lambda_bc * l_b
        loss.backward()
        opt.step()
        lv = float(loss.item())
        losses.append(lv)
        if loss_callback is not None and (epoch + 1) % max(1, n_epochs // 40) == 0:
            loss_callback(epoch + 1, lv)

    model.eval()
    g = np.linspace(0.0, 1.0, 50)
    xg, yg = np.meshgrid(g, g)
    pts = np.stack([xg.ravel(), yg.ravel()], axis=1).astype(np.float32)
    with torch.no_grad():
        c_pred = model(torch.tensor(pts)).numpy().ravel().reshape(xg.shape)
    c_true = np.asarray(analytical(xg, yg), dtype=np.float64)
    rmse = float(np.sqrt(np.mean((c_pred - c_true) ** 2)))
    return xg, yg, c_true, c_pred, rmse, losses


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def make_noisy_1d(
    analytical: Callable[[np.ndarray], np.ndarray],
    t_min: float,
    t_max: float,
    n: int,
    sigma: float,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(t_min, t_max, n, dtype=np.float64)
    y = np.asarray(analytical(t), dtype=np.float64) + rng.normal(0.0, sigma, size=n)
    return t.astype(np.float32), y.astype(np.float32)


def subsample_1d(t: np.ndarray, y: np.ndarray, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    if n >= len(t):
        return t.copy(), y.copy()
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(t), size=n, replace=False))
    return t[idx], y[idx]


def truncate_tail(t: np.ndarray, y: np.ndarray, drop_frac: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    n_keep = max(3, int(round(len(t) * (1.0 - drop_frac))))
    order = np.argsort(t)
    keep = order[:n_keep]
    return t[keep], y[keep]


# ---------------------------------------------------------------------------
# UI: 1D experiment
# ---------------------------------------------------------------------------


def build_experiment_1d(
    *,
    analytical: Callable[[np.ndarray], np.ndarray],
    loss_data_fn: Callable,
    loss_physics_fn: Callable,
    loss_ic_fn: Callable,
    t_min: float,
    t_max: float,
    ylabel: str,
    title: str,
    mode: str = "noise_n",
    base_t: np.ndarray | None = None,
    base_y: np.ndarray | None = None,
    default_epochs: int | None = None,
) -> widgets.Widget:
    """mode: noise_n | epochs_focus | truncate

    Стартовые ползунки намеренно «плохие», чтобы первая попытка явно промахивалась.
    """
    # Общий плохой старт: сильный вес данных, нет физики, большой lr
    lambda_data = _slider("λ данные", 5.0, 0.0, 5.0, 0.1)
    lambda_phys = _slider("λ физика", 0.0, 0.0, 5.0, 0.1)
    lambda_ic = _slider("λ НУ", 0.0, 0.0, 5.0, 0.1)
    lr = _slider("lr", 5e-2, 1e-4, 5e-2, 1e-3)

    extra: list[widgets.Widget] = []
    sigma = n_points = truncate = None
    if mode == "noise_n":
        epochs0 = default_epochs if default_epochs is not None else 200
        n_epochs = _int_slider("эпохи", epochs0, 100, 2000, 50)
        sigma = _slider("σ шум", 0.35, 0.0, 0.4, 0.01)
        n_points = _int_slider("N точек", 6, 5, 80, 1)
        extra = [sigma, n_points]
    elif mode == "epochs_focus":
        epochs0 = default_epochs if default_epochs is not None else 100
        n_epochs = _int_slider("эпохи", epochs0, 100, 2000, 50)
    elif mode == "truncate":
        epochs0 = default_epochs if default_epochs is not None else 200
        n_epochs = _int_slider("эпохи", epochs0, 100, 2000, 50)
        # Экстраполяция без физики — типичный провал
        truncate = widgets.Checkbox(value=True, description="убрать последние 30% (экстраполяция)")
        extra = [truncate]
    else:
        epochs0 = default_epochs if default_epochs is not None else 200
        n_epochs = _int_slider("эпохи", epochs0, 100, 2000, 50)

    btn = widgets.Button(description="Переобучить", button_style="primary", icon="play")
    status = widgets.HTML()
    score = widgets.HTML()
    out = widgets.Output()
    log = AttemptLog()

    def _update_score() -> None:
        best = "—" if log.best_rmse == float("inf") else f"{log.best_rmse:.4f}"
        goal = "✓ цель!" if log.best_rmse < RMSE_GOAL else f"цель RMSE < {RMSE_GOAL}"
        score.value = (
            f"<b>Попытки:</b> {log.n}/{MAX_ATTEMPTS} &nbsp;|&nbsp; "
            f"<b>Лучший RMSE:</b> {best} &nbsp;|&nbsp; {goal}"
        )

    def _prepare_data() -> tuple[np.ndarray, np.ndarray, float, float]:
        if mode == "noise_n":
            assert sigma is not None and n_points is not None
            t, y = make_noisy_1d(
                analytical, t_min, t_max, int(n_points.value), float(sigma.value), seed=log.n + 1
            )
            return t, y, t_min, t_max
        assert base_t is not None and base_y is not None
        t, y = base_t.copy(), base_y.copy()
        plot_tmax = float(np.max(base_t))
        if mode == "truncate" and truncate is not None and truncate.value:
            t, y = truncate_tail(t, y, 0.3)
        return t, y, float(np.min(base_t)), plot_tmax

    def _on_train(_b=None) -> None:
        if log.n >= MAX_ATTEMPTS:
            status.value = (
                f"<span style='color:#b00020'>Лимит {MAX_ATTEMPTS} попыток. "
                f"Лучший RMSE: {log.best_rmse:.4f}</span>"
            )
            return
        btn.disabled = True
        status.value = "<b>Обучаем…</b>"
        t_data, y_data, lo, hi = _prepare_data()
        loss_trace: list[tuple[int, float]] = []

        def cb(ep, lv):
            loss_trace.append((ep, lv))
            with out:
                clear_output(wait=True)
                fig, ax = plt.subplots(1, 1, figsize=(5.5, 3.2))
                ax.plot([e for e, _ in loss_trace], [v for _, v in loss_trace], color="purple", lw=1.2)
                ax.set_yscale("log")
                ax.set_xlabel("epoch")
                ax.set_ylabel("loss")
                ax.set_title("loss vs epoch (live)")
                ax.grid(True, alpha=0.3)
                plt.show()

        try:
            t_grid, y_true, y_pred, rmse, losses = train_1d(
                t_data=t_data,
                y_data=y_data,
                t_min=lo,
                t_max=hi,
                analytical=analytical,
                loss_data_fn=loss_data_fn,
                loss_physics_fn=loss_physics_fn,
                loss_ic_fn=loss_ic_fn,
                lambda_data=float(lambda_data.value),
                lambda_phys=float(lambda_phys.value),
                lambda_ic=float(lambda_ic.value),
                n_epochs=int(n_epochs.value),
                lr=float(lr.value),
                seed=42 + log.n,
                loss_callback=cb,
            )
            log.n += 1
            log.history.append(rmse)
            log.best_rmse = min(log.best_rmse, rmse)
            _update_score()
            hit = rmse < RMSE_GOAL
            status.value = (
                f"<b>Попытка {log.n}:</b> RMSE = <code>{rmse:.4f}</code> "
                + ("— <span style='color:green'>цель достигнута!</span>" if hit else "")
            )
            with out:
                clear_output(wait=True)
                fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
                axes[0].scatter(t_data, y_data, c="red", s=22, label="данные", zorder=3)
                axes[0].plot(t_grid, y_true, "k--", lw=1.5, label="аналитика")
                axes[0].plot(t_grid, y_pred, "b", lw=1.4, label="PINN")
                if mode == "truncate" and truncate is not None and truncate.value:
                    axes[0].axvline(float(np.max(t_data)), color="orange", ls=":", label="край обучения")
                axes[0].set_xlabel("t")
                axes[0].set_ylabel(ylabel)
                axes[0].set_title(f"{title} | RMSE={rmse:.4f}")
                axes[0].legend(fontsize=8)
                axes[0].grid(True, alpha=0.3)

                axes[1].plot(np.arange(1, len(losses) + 1), losses, color="purple", lw=1.0)
                if loss_trace:
                    ep, lv = zip(*loss_trace)
                    axes[1].scatter(ep, lv, s=10, c="purple", alpha=0.5)
                axes[1].set_xlabel("epoch")
                axes[1].set_ylabel("loss")
                axes[1].set_title("loss vs epoch")
                axes[1].set_yscale("log")
                axes[1].grid(True, alpha=0.3)
                plt.tight_layout()
                plt.show()
        except NotImplementedError:
            status.value = (
                "<span style='color:#b00020'>Сначала реализуйте loss_* выше, "
                "затем запускайте эксперимент.</span>"
            )
        except Exception as exc:  # noqa: BLE001
            status.value = f"<span style='color:#b00020'>Ошибка: {exc}</span>"
        finally:
            btn.disabled = False

    btn.on_click(_on_train)
    _update_score()
    controls = widgets.VBox(
        [
            widgets.HTML("<b>Веса PINN</b> (влияние данных / физики / начальных условий)"),
            lambda_data,
            lambda_phys,
            lambda_ic,
            widgets.HTML("<b>Обучение</b>"),
            n_epochs,
            lr,
            *([widgets.HTML("<b>Данные</b>")] + extra if extra else []),
            btn,
            score,
            status,
        ]
    )
    return widgets.VBox([controls, out])  # без display(): иначе Jupyter покажет GUI дважды


# ---------------------------------------------------------------------------
# UI: 2D experiment
# ---------------------------------------------------------------------------


def build_experiment_2d(
    *,
    analytical: Callable,
    loss_data_fn: Callable,
    loss_physics_fn: Callable,
    loss_bc_fn: Callable,
    title: str,
    mode: str = "subsample",
    base_x: np.ndarray | None = None,
    base_y: np.ndarray | None = None,
    base_c: np.ndarray | None = None,
    default_epochs: int | None = None,
    click_sigma: float = 0.02,
) -> widgets.Widget:
    """mode: subsample | click

    Стартовые ползунки намеренно «плохие», чтобы первая попытка явно промахивалась.
    """
    # Плохой старт: сильные данные + ГУ, нет физики, большой lr, мало эпох
    lambda_data = _slider("λ данные", 5.0, 0.0, 5.0, 0.1)
    lambda_phys = _slider("λ физика", 0.0, 0.0, 5.0, 0.1)
    lambda_bc = _slider("λ ГУ", 20.0, 0.0, 20.0, 0.5)
    epochs0 = default_epochs if default_epochs is not None else 150
    n_epochs = _int_slider("эпохи", epochs0, 100, 1500, 50)
    lr = _slider("lr", 5e-2, 1e-4, 5e-2, 1e-3)

    n_points = None
    click_btn = None
    click_state: dict[str, np.ndarray | None] = {"x": None, "y": None, "c": None}

    extra: list[widgets.Widget] = []
    if mode == "subsample":
        n_points = _int_slider("N точек", 10, 10, 80, 1)
        extra = [n_points]
    else:
        click_btn = widgets.Button(description="Случайные измерения (8 шт.)", icon="crosshairs")
        info = widgets.HTML(
            "<i>Нажмите кнопку — сгенерируются точки на поле "
            "(кликер matplotlib/ipympl опционален).</i>"
        )
        extra = [info, click_btn]

        def _random_clicks(_b=None) -> None:
            rng = np.random.default_rng(log.n + 7)
            n = 8
            x = rng.uniform(0.05, 0.95, size=n).astype(np.float32)
            y = rng.uniform(0.05, 0.95, size=n).astype(np.float32)
            c = analytical(x, y).astype(np.float32) + rng.normal(0, click_sigma, size=n).astype(
                np.float32
            )
            click_state["x"], click_state["y"], click_state["c"] = x, y, c
            status.value = f"Случайные измерения: {n} точек готовы. Жмите «Переобучить»."

        click_btn.on_click(_random_clicks)

    btn = widgets.Button(description="Переобучить", button_style="primary", icon="play")
    status = widgets.HTML()
    score = widgets.HTML()
    out = widgets.Output()
    log = AttemptLog()

    def _update_score() -> None:
        best = "—" if log.best_rmse == float("inf") else f"{log.best_rmse:.4f}"
        goal = "✓ цель!" if log.best_rmse < RMSE_GOAL else f"цель RMSE < {RMSE_GOAL}"
        score.value = (
            f"<b>Попытки:</b> {log.n}/{MAX_ATTEMPTS} &nbsp;|&nbsp; "
            f"<b>Лучший RMSE:</b> {best} &nbsp;|&nbsp; {goal}"
        )

    def _prepare() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if mode == "subsample":
            assert base_x is not None and base_y is not None and base_c is not None
            assert n_points is not None
            n = int(n_points.value)
            if n >= len(base_x):
                return base_x.copy(), base_y.copy(), base_c.copy()
            rng = np.random.default_rng(log.n + 3)
            idx = np.sort(rng.choice(len(base_x), size=n, replace=False))
            return base_x[idx], base_y[idx], base_c[idx]
        if click_state["x"] is None:
            raise RuntimeError("Сначала нажмите «Случайные измерения».")
        return click_state["x"], click_state["y"], click_state["c"]  # type: ignore[return-value]

    def _on_train(_b=None) -> None:
        if log.n >= MAX_ATTEMPTS:
            status.value = f"<span style='color:#b00020'>Лимит {MAX_ATTEMPTS} попыток.</span>"
            return
        btn.disabled = True
        status.value = "<b>Обучаем (2D)…</b>"
        try:
            xd, yd, cd = _prepare()
            xg, yg, c_true, c_pred, rmse, losses = train_2d(
                x_data=xd,
                y_data=yd,
                c_data=cd,
                analytical=analytical,
                loss_data_fn=loss_data_fn,
                loss_physics_fn=loss_physics_fn,
                loss_bc_fn=loss_bc_fn,
                lambda_data=float(lambda_data.value),
                lambda_phys=float(lambda_phys.value),
                lambda_bc=float(lambda_bc.value),
                n_epochs=int(n_epochs.value),
                lr=float(lr.value),
                seed=42 + log.n,
            )
            log.n += 1
            log.history.append(rmse)
            log.best_rmse = min(log.best_rmse, rmse)
            _update_score()
            hit = rmse < RMSE_GOAL
            status.value = (
                f"<b>Попытка {log.n}:</b> RMSE = <code>{rmse:.4f}</code> "
                + ("— <span style='color:green'>цель!</span>" if hit else "")
            )
            with out:
                clear_output(wait=True)
                fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True)
                vmin = float(min(c_true.min(), c_pred.min()))
                vmax = float(max(c_true.max(), c_pred.max()))
                for ax, field, lab in zip(
                    axes[:2],
                    [c_true, c_pred],
                    ["аналитика", "PINN"],
                ):
                    pcm = ax.pcolormesh(xg, yg, field, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax)
                    ax.scatter(xd, yd, s=12, c="white", edgecolors="k", linewidths=0.4)
                    ax.set_aspect("equal")
                    ax.set_title(lab)
                    fig.colorbar(pcm, ax=ax, fraction=0.046)
                axes[2].plot(np.arange(1, len(losses) + 1), losses, color="purple", lw=1.0)
                axes[2].set_yscale("log")
                axes[2].set_title(f"loss | RMSE={rmse:.4f}")
                axes[2].set_xlabel("epoch")
                axes[2].grid(True, alpha=0.3)
                fig.suptitle(title, fontsize=12)
                plt.show()
        except NotImplementedError:
            status.value = "<span style='color:#b00020'>Сначала реализуйте loss_* выше.</span>"
        except Exception as exc:  # noqa: BLE001
            status.value = f"<span style='color:#b00020'>Ошибка: {exc}</span>"
        finally:
            btn.disabled = False

    btn.on_click(_on_train)
    _update_score()
    return widgets.VBox(  # без display(): иначе Jupyter покажет GUI дважды
        [
            widgets.HTML("<b>Веса PINN</b> (данные / физика / граничные условия)"),
            lambda_data,
            lambda_phys,
            lambda_bc,
            widgets.HTML("<b>Обучение</b>"),
            n_epochs,
            lr,
            *([widgets.HTML("<b>Данные</b>")] + extra if extra else []),
            btn,
            score,
            status,
            out,
        ]
    )
