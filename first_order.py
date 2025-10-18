import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. Определение функции с дифференциальными уравнениями
def first_order_reaction(t, y, k):
    """
    Описывает систему ОДУ для реакции первого порядка A -> B.
    y[0] -> концентрация [A]
    y[1] -> концентрация [B]
    k -> константа скорости
    """
    A = y[0]
    B = y[1]
    
    # d[A]/dt = -k * [A]
    dAdt = -k * A
    
    # d[B]/dt = k * [A]
    dBdt = k * A
    
    return [dAdt, dBdt]

# 2. Установка параметров и начальных условий
k = 0.1  # Константа скорости (с⁻¹)
A0 = 1.0   # Начальная концентрация [A] (М)
B0 = 0.0   # Начальная концентрация [B] (М)
initial_conditions = [A0, B0]

# 3. Установка временного интервала для симуляции
t_span = [0, 50]  # От 0 до 50 секунд
t_eval = np.linspace(t_span[0], t_span[1], 100) # Точки времени для вывода

# 4. Решение системы ОДУ
# solve_ivp - это решатель задач с начальными значениями (Initial Value Problem)
solution = solve_ivp(
    fun=first_order_reaction, 
    t_span=t_span, 
    y0=initial_conditions, 
    args=(k,), # доп. аргументы для функции (константа k)
    dense_output=True,
    t_eval=t_eval
)

# 5. Визуализация результатов
plt.style.use('seaborn-v0_8-notebook')
plt.figure(figsize=(10, 6))
plt.plot(solution.t, solution.y[0], label='[A]', linewidth=2)
plt.plot(solution.t, solution.y[1], label='[B]', linewidth=2)

plt.title('Кинетика реакции первого порядка (A ⟶ B)', fontsize=16)
plt.xlabel('Время (с)', fontsize=12)
plt.ylabel('Концентрация (М)', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True)
plt.show()
