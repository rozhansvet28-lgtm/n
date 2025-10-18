import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def reversible_reaction(t, y, k1, k_minus1):
    """
    Описывает систему ОДУ для обратимой реакции A <-> B.
    y[0] -> [A]
    y[1] -> [B]
    """
    A, B = y
    dAdt = -k1 * A + k_minus1 * B
    dBdt = k1 * A - k_minus1 * B
    return [dAdt, dBdt]

# Начальные условия
initial_conditions = [1.0, 0.0]  # [A]₀ = 1.0, [B]₀ = 0.0
t_span = [0, 50]
t_eval = np.linspace(t_span[0], t_span[1], 200)

# Сценарии
scenarios = {
    "k₁ > k₋₁ (Продукты преобладают)": (0.2, 0.05),
    "k₁ < k₋₁ (Реагенты преобладают)": (0.05, 0.2),
    "k₁ = k₋₁": (0.1, 0.1)
}

plt.style.use('seaborn-v0_8-notebook')
fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharey=True)
fig.suptitle('Моделирование обратимой реакции A ⇌ B', fontsize=20)

for i, (title, (k1, k_minus1)) in enumerate(scenarios.items()):
    solution = solve_ivp(
        fun=reversible_reaction,
        t_span=t_span,
        y0=initial_conditions,
        args=(k1, k_minus1),
        t_eval=t_eval
    )
    
    ax = axes[i]
    ax.plot(solution.t, solution.y[0], label='[A]', linewidth=2)
    ax.plot(solution.t, solution.y[1], label='[B]', linewidth=2)
    ax.axhline(y=solution.y[0][-1], color='blue', linestyle='--', alpha=0.7)
    ax.axhline(y=solution.y[1][-1], color='orange', linestyle='--', alpha=0.7)
    
    # Текст с равновесными концентрациями
    eq_A = f"[A]ₑᵩ ≈ {solution.y[0][-1]:.2f}"
    eq_B = f"[B]ₑᵩ ≈ {solution.y[1][-1]:.2f}"
    ax.text(0.5, 0.6, f'{eq_A}\n{eq_B}', transform=ax.transAxes, fontsize=12,
            verticalalignment='center', bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.5))
    
    ax.set_title(f'{title}\nKₑᵩ = {k1/k_minus1:.2f}', fontsize=14)
    ax.set_xlabel('Время (с)', fontsize=12)
    ax.grid(True)
    ax.legend()

axes[0].set_ylabel('Концентрация (М)', fontsize=12)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()
