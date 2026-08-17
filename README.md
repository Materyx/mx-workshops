# mx-workshops

Материалы открытых семинаров [Materyx](https://materyx.ru).

## PINN — Красноярск 2026

Практика по Physics-Informed Neural Networks (PyTorch).

- [Воркшоп](2026/01_Krasnoyarsk/PINN/workshop/) — 6 ноутбуков, ползунки → «Переобучить», цель **RMSE < 0.05** за 10 попыток
- [Примеры](2026/01_Krasnoyarsk/PINN/examples/) — скрипты для показа
- [Подробнее](2026/01_Krasnoyarsk/PINN/README.md)

### Google Colab

Откройте ноутбук → ячейка **Google Colab** → **Runtime → Restart session** → Run all.

| Задача | Colab |
|--------|--------|
| Свободное падение | [Открыть](https://colab.research.google.com/github/Materyx/mx-workshops/blob/main/2026/01_Krasnoyarsk/PINN/workshop/01_free_fall.ipynb) |
| Гармонический осциллятор | [Открыть](https://colab.research.google.com/github/Materyx/mx-workshops/blob/main/2026/01_Krasnoyarsk/PINN/workshop/02_harmonic_oscillator.ipynb) |
| Кинетика 1-го порядка | [Открыть](https://colab.research.google.com/github/Materyx/mx-workshops/blob/main/2026/01_Krasnoyarsk/PINN/workshop/03_first_order_kinetics.ipynb) |
| Обратимая реакция | [Открыть](https://colab.research.google.com/github/Materyx/mx-workshops/blob/main/2026/01_Krasnoyarsk/PINN/workshop/04_reversible_reaction.ipynb) |
| Диффузия–реакция 2D | [Открыть](https://colab.research.google.com/github/Materyx/mx-workshops/blob/main/2026/01_Krasnoyarsk/PINN/workshop/05_diffusion_reaction_2d.ipynb) |
| Диффузия с источником 2D | [Открыть](https://colab.research.google.com/github/Materyx/mx-workshops/blob/main/2026/01_Krasnoyarsk/PINN/workshop/06_diffusion_source_2d.ipynb) |

### Локально

```bash
cd 2026/01_Krasnoyarsk/PINN
pip install -r requirements.txt
python -m jupyter lab workshop/
```

## Лицензия

[MIT](LICENSE) © Materyx
