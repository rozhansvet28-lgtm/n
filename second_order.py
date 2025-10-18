import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. Определение функции с дифференциальными уравнениями
def second_order_reaction(t, y, k):
    """
    Описывает систему ОДУ для реакции второго порядка A + B -> C.
    y[0] -> концентрация [A]
    y[1] -> концентрация [B]
    y[2] -> концентрация [C]
    k -> константа скорости
    """
    A = y[0]
    B = y[1]
    C = y[2]
    
    # Скорость реакции
    reaction_rate = k * A * B
    
    # d[A]/dt = -k * [A] * [B]
    dAdt = -reaction_rate
    
    # d[B]/dt = -k * [A] * [B]
    dBdt = -reaction_rate
    
    # d[C]/dt = k * [A] * [B]
    dCdt = reaction_rate
    
    return [dAdt, dBdt, dCdt]

# 2. Установка параметров и начальных условий
k = 0.5  # Константа скорости (л·моль⁻¹·с⁻¹)
A0 = 1.0   # Начальная концентрация [A] (М)
B0 = 1.0   # Начальная концентрация [B] (М)
C0 = 0.0   # Начальная концентрация [C] (М)
initial_conditions = [A0, B0, C0]

# 3. Установка временного интервала для симуляции
t_span = [0, 10] # От 0 до 10 секунд
t_eval = np.linspace(t_span[0], t_span[1], 100)

# 4. Решение системы ОДУ
solution = solve_ivp(
    fun=second_order_reaction, 
    t_span=t_span, 
    y0=initial_conditions, 
    args=(k,),
    dense_output=True,
    t_eval=t_eval
)

# 5. Визуализация результатов
plt.style.use('seaborn-v0_8-notebook')
plt.figure(figsize=(10, 6))
plt.plot(solution.t, solution.y[0], label='[A]', linewidth=2)
plt.plot(solution.t, solution.y[1], label='[B]', linestyle='--', linewidth=2)
plt.plot(solution.t, solution.y[2], label='[C]', linewidth=2)

plt.title('Кинетика реакции второго порядка (A + B ⟶ C)', fontsize=16)
plt.xlabel('Время (с)', fontsize=12)
plt.ylabel('Концентрация (М)', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True)
plt.show()
