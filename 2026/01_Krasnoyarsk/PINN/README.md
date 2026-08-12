# PINN — Красноярск 2026

Демо и практика по Physics-Informed Neural Networks.

```
PINN/
├── examples/   # скрипты для показа
├── workshop/   # Jupyter: 6 задач + интерактив
├── assets/     # картинки для слайдов
└── internal/   # служебное
```

## Установка

```bash
cd 2026/01_Krasnoyarsk/PINN
python3 -m pip install -r requirements.txt
python3 -m ipykernel install --user --name pinn --display-name "PINN"
```

## Workshop

Интерактив: ползунки → «Переобучить» → цель **RMSE < 0.05** за **10 попыток**. Старт нарочно плохой. Лучше в JupyterLab в браузере.

```bash
python3 -m jupyter lab workshop/
```

Kernel: **PINN**. Ячейки сверху вниз, эксперимент — в конце.

### Google Colab

Откройте `.ipynb` в Colab → выполните ячейку **Google Colab** (clone + `pip`) → **Runtime → Restart session** → Run all. Локально эту ячейку пропускайте.

| Ноутбук | Фокус эксперимента |
|---------|-------------------|
| `01_free_fall` | σ, N |
| `02_harmonic_oscillator` | эпохи, lr |
| `03_first_order_kinetics` | σ, N |
| `04_reversible_reaction` | экстраполяция (−30%) |
| `05_diffusion_reaction_2d` | N, λ ГУ |
| `06_diffusion_source_2d` | свои измерения |

## Examples

```bash
python3 examples/pinn_ball_trajectory.py
python3 examples/pinn_pendulum.py
python3 examples/pinn_heat_transfer_2d.py
```

Вывод: `examples/output/`.

## Internal

Служебные скрипты: трекинг видео, оценка параметров, пересборка `assets/` и `workshop/data/`. Для CV: `pip install opencv-python`.
