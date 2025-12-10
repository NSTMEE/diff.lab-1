# diff.lab-1
Численное решение задачи Коши для уравнения первого порядка (вар. 15)
"""
================================================================================
ЛАБОРАТОРНАЯ РАБОТА №1
Численное решение задачи Коши для обыкновенного дифференциального уравнения
методами Эйлера, Хойна и Рунге-Кутты 4-го порядка

Дифференциальное уравнение:
           y²·ln(x) - y
y' = ————————————————,     y(1) = 2/3
              x

Точное аналитическое решение:
            1
y(x) = ————————————
        ln(x) + 1 + 0.5x

Студент: Хлысталова Анастасия
Группа: z3201
Дата выполнения: 11.12.2025
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# ==============================================================================
# МАТЕМАТИЧЕСКИЕ ФУНКЦИИ И МЕТОДЫ
# ==============================================================================

def exact_solution(x):
    """
    ТОЧНОЕ АНАЛИТИЧЕСКОЕ РЕШЕНИЕ дифференциального уравнения.
    
    Решение: y(x) = 1 / (ln(x) + 1 + 0.5*x)
    """
    return 1 / (np.log(x) + 1 + 0.5 * x)


def f(x, y):
    """
    Правая часть дифференциального уравнения y' = f(x, y).
    """
    return (y**2 * np.log(x) - y) / x


def euler_method(x0, y0, b, n):
    """
    МЕТОД ЭЙЛЕРА (явный, первый порядок точности)
    
    Формула: y_{i+1} = y_i + h * f(x_i, y_i)
    """
    h = (b - x0) / n
    x_vals = np.linspace(x0, b, n + 1)
    y_vals = np.zeros(n + 1)
    y_vals[0] = y0
    
    for i in range(n):
        y_vals[i+1] = y_vals[i] + h * f(x_vals[i], y_vals[i])
    
    return x_vals, y_vals


def heun_method(x0, y0, b, n):
    """
    МЕТОД ХОЙНА (улучшенный метод Эйлера, второй порядок точности)
    
    Формулы:
    ỹ_{i+1} = y_i + h * f(x_i, y_i)
    y_{i+1} = y_i + h/2 * [f(x_i, y_i) + f(x_{i+1}, ỹ_{i+1})]
    """
    h = (b - x0) / n
    x_vals = np.linspace(x0, b, n + 1)
    y_vals = np.zeros(n + 1)
    y_vals[0] = y0
    
    for i in range(n):
        k1 = f(x_vals[i], y_vals[i])
        y_pred = y_vals[i] + h * k1
        k2 = f(x_vals[i] + h, y_pred)
        y_vals[i+1] = y_vals[i] + (h / 2) * (k1 + k2)
    
    return x_vals, y_vals


def rk4_method(x0, y0, b, n):
    """
    КЛАССИЧЕСКИЙ МЕТОД РУНГЕ-КУТТЫ 4-ГО ПОРЯДКА
    
    Формулы:
    k1 = f(x_i, y_i)
    k2 = f(x_i + h/2, y_i + h/2 * k1)
    k3 = f(x_i + h/2, y_i + h/2 * k2)
    k4 = f(x_i + h, y_i + h * k3)
    y_{i+1} = y_i + h/6 * (k1 + 2*k2 + 2*k3 + k4)
    """
    h = (b - x0) / n
    x_vals = np.linspace(x0, b, n + 1)
    y_vals = np.zeros(n + 1)
    y_vals[0] = y0
    
    for i in range(n):
        k1 = f(x_vals[i], y_vals[i])
        k2 = f(x_vals[i] + h/2, y_vals[i] + (h/2) * k1)
        k3 = f(x_vals[i] + h/2, y_vals[i] + (h/2) * k2)
        k4 = f(x_vals[i] + h, y_vals[i] + h * k3)
        
        y_vals[i+1] = y_vals[i] + (h / 6) * (k1 + 2*k2 + 2*k3 + k4)
    
    return x_vals, y_vals


def calculate_errors(exact_x, exact_y, approx_x, approx_y):
    """
    Вычисление абсолютной и относительной погрешностей.
    """
    exact_on_approx = np.interp(approx_x, exact_x, exact_y)
    
    absolute_errors = np.abs(exact_on_approx - approx_y)
    delta = np.max(absolute_errors)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        relative_errors = np.abs((exact_on_approx - approx_y) / approx_y)
        relative_errors = np.nan_to_num(relative_errors, nan=0.0, posinf=0.0, neginf=0.0)
    
    delta_rel = np.max(relative_errors) if np.any(relative_errors > 0) else 0.0
    
    return delta, delta_rel, absolute_errors, relative_errors


def format_scientific(value):
    """
    Форматирование числа в научной нотации с красивым выводом степеней.
    """
    if value == 0:
        return "0"
    
    exponent = int(np.floor(np.log10(abs(value))))
    coefficient = value / (10**exponent)
    
    if exponent == 0:
        return f"{coefficient:.4f}"
    elif exponent == 1:
        return f"{coefficient:.4f}×10"
    elif exponent == -1:
        return f"{coefficient:.4f}×10⁻¹"
    else:
        superscript_map = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
        exp_str = str(exponent).translate(superscript_map)
        return f"{coefficient:.4f}×10{exp_str}"


# ==============================================================================
# ГРАФИЧЕСКИЙ ИНТЕРФЕЙС (GUI)
# ==============================================================================

class NumericalMethodGUI:
    """
    Класс графического интерфейса для решения дифференциального уравнения.
    """
    
    def __init__(self, root):
        """
        Инициализация главного окна приложения.
        """
        self.root = root
        self.root.title("Лабораторная работа №1: Численные методы решения ДУ")
        self.root.geometry("1400x900")
        
        # Создаем структуру окна с прокруткой
        self._create_scrollable_window()
        # Создаем элементы интерфейса
        self._setup_interface()
    
    def _create_scrollable_window(self):
        """Создание главного окна с возможностью прокрутки."""
        # Главный канвас с полосами прокрутки
        self.canvas = tk.Canvas(self.root, borderwidth=0, bg='white')
        self.v_scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=self.canvas.yview)
        self.h_scrollbar = ttk.Scrollbar(self.root, orient="horizontal", command=self.canvas.xview)
        
        # Прокручиваемая область
        self.scrollable_frame = ttk.Frame(self.canvas)
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.v_scrollbar.set, xscrollcommand=self.h_scrollbar.set)
        
        # Размещение элементов
        self.canvas.pack(side="left", fill="both", expand=True)
        self.v_scrollbar.pack(side="right", fill="y")
        self.h_scrollbar.pack(side="bottom", fill="x")
    
    def _setup_interface(self):
        """Создание всех элементов интерфейса."""
        # ==================== ЗАГОЛОВОК ====================
        header_frame = ttk.Frame(self.scrollable_frame)
        header_frame.pack(fill=tk.X, padx=20, pady=(10, 5))
        
        # Основной заголовок
        title_label = tk.Label(
            header_frame, 
            text="ЧИСЛЕННОЕ РЕШЕНИЕ ДИФФЕРЕНЦИАЛЬНОГО УРАВНЕНИЯ", 
            font=('Arial', 16, 'bold'),
            foreground='darkblue'
        )
        title_label.pack(pady=(0, 5))
        
        # ==================== УРАВНЕНИЕ ====================
        eq_frame = ttk.LabelFrame(
            self.scrollable_frame, 
            text="Дифференциальное уравнение", 
            padding=15
        )
        eq_frame.pack(fill=tk.X, padx=20, pady=10)
        
        # Контейнер для уравнения
        eq_container = tk.Frame(eq_frame, bg='white')
        eq_container.pack()
        
        # Уравнение с правильным форматированием
        eq_text = """        y²·ln(x) - y
y' = ————————————————
             x
        
Начальное условие: y(1) = 2/3"""
        
        eq_label = tk.Label(
            eq_container, 
            text=eq_text, 
            font=('Courier New', 14, 'bold'),
            bg='white',
            justify='center'
        )
        eq_label.pack()
        
        # ==================== ИНФОРМАЦИЯ О МЕТОДАХ ====================
        info_frame = ttk.LabelFrame(
            self.scrollable_frame, 
            text="Теоретическая справка", 
            padding=10
        )
        info_frame.pack(fill=tk.X, padx=20, pady=10)
        
        info_text = """
ТОЧНОЕ АНАЛИТИЧЕСКОЕ РЕШЕНИЕ:
              1
y(x) = ——————————————
       ln(x) + 1 + 0.5x

ЧИСЛЕННЫЕ МЕТОДЫ:
1. Метод Эйлера (первый порядок точности):
   y_{i+1} = y_i + h·f(x_i, y_i)
   
2. Метод Хойна (второй порядок точности):
   Предиктор: ỹ_{i+1} = y_i + h·f(x_i, y_i)
   Корректор: y_{i+1} = y_i + h/2·[f(x_i, y_i) + f(x_{i+1}, ỹ_{i+1})]
   
3. Метод Рунге-Кутты 4-го порядка:
   k1 = f(x_i, y_i)
   k2 = f(x_i + h/2, y_i + h/2·k1)
   k3 = f(x_i + h/2, y_i + h/2·k2)
   k4 = f(x_i + h, y_i + h·k3)
   y_{i+1} = y_i + h/6·(k1 + 2k2 + 2k3 + k4)
"""
        
        info_widget = scrolledtext.ScrolledText(
            info_frame, 
            height=8, 
            width=100,
            font=('Courier New', 10),
            bg='#f0f8ff',
            relief=tk.FLAT
        )
        info_widget.insert(tk.END, info_text)
        info_widget.configure(state='disabled')
        info_widget.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # ==================== ПАРАМЕТРЫ ====================
        param_frame = ttk.LabelFrame(
            self.scrollable_frame, 
            text="Параметры расчета", 
            padding=15
        )
        param_frame.pack(fill=tk.X, padx=20, pady=10)
        
        param_grid = tk.Frame(param_frame)
        param_grid.pack()
        
        # Поле для параметра b
        tk.Label(
            param_grid, 
            text="Конечная точка b:", 
            font=('Arial', 12)
        ).grid(row=0, column=0, sticky=tk.W, padx=10, pady=10, rowspan=2)
        
        self.b_entry = ttk.Entry(param_grid, width=15, font=('Arial', 12))
        self.b_entry.grid(row=0, column=1, padx=10, pady=10, rowspan=2)
        self.b_entry.insert(0, "2.0")  # Значение по умолчанию
        
        tk.Label(
            param_grid, 
            text="(b > 1)", 
            font=('Arial', 10, 'italic')
        ).grid(row=0, column=2, sticky=tk.W, padx=5, pady=10)
        
        # Поле для параметра n
        tk.Label(
            param_grid, 
            text="Количество шагов n:", 
            font=('Arial', 12)
        ).grid(row=2, column=0, sticky=tk.W, padx=10, pady=10, rowspan=2)
        
        self.n_entry = ttk.Entry(param_grid, width=15, font=('Arial', 12))
        self.n_entry.grid(row=2, column=1, padx=10, pady=10, rowspan=2)
        self.n_entry.insert(0, "10")  # Значение по умолчанию
        
        tk.Label(
            param_grid, 
            text="(n ∈ N)", 
            font=('Arial', 10, 'italic')
        ).grid(row=2, column=2, sticky=tk.W, padx=5, pady=10)
        
        # Кнопка расчета
        self.calc_button = tk.Button(
            param_grid, 
            text="ВЫЧИСЛИТЬ", 
            command=self.solve_and_plot,
            font=('Arial', 12, 'bold'),
            bg='#0078D7',
            fg='white',
            padx=20,
            pady=10,
            relief=tk.RAISED,
            borderwidth=3,
            cursor="hand2"
        )
        self.calc_button.grid(row=0, column=3, rowspan=4, padx=30, pady=10, sticky=tk.NS)
        
        # ==================== ГРАФИКИ ====================
        self.graph_frame = ttk.LabelFrame(
            self.scrollable_frame, 
            text="Графики решений и погрешностей", 
            padding=10
        )
        self.graph_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Заглушка для графиков (показывается до первого расчета)
        self.graph_placeholder = tk.Label(
            self.graph_frame, 
            text="Графики появятся здесь после нажатия кнопки 'ВЫЧИСЛИТЬ'", 
            font=('Arial', 11, 'italic'),
            foreground='gray'
        )
        self.graph_placeholder.pack(expand=True)
        
        # ==================== РЕЗУЛЬТАТЫ ====================
        self.result_frame = ttk.LabelFrame(
            self.scrollable_frame, 
            text="Результаты и погрешности", 
            padding=15
        )
        self.result_frame.pack(fill=tk.X, padx=20, pady=10)
        
        self.result_text = tk.Text(
            self.result_frame, 
            height=8, 
            width=100, 
            font=('Courier New', 11),
            bg='#f8f9fa',
            relief=tk.FLAT
        )
        self.result_text.pack(fill=tk.X, padx=5, pady=5)
        
        # ==================== ТАБЛИЦА ====================
        table_frame = ttk.LabelFrame(
            self.scrollable_frame, 
            text="Таблица значений в узлах сетки", 
            padding=15
        )
        table_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 15))
        
        # Контейнер для таблицы с прокруткой
        tree_frame = ttk.Frame(table_frame)
        tree_frame.pack(fill=tk.BOTH, expand=True)
        
        # Определение колонок
        columns = ("k", "x_k", "Точное y(x_k)", "Метод Эйлера", "Метод Хойна", "Метод РК4")
        self.table_tree = ttk.Treeview(
            tree_frame, 
            columns=columns, 
            show="headings", 
            height=8
        )
        
        # Настройка заголовков и ширины колонок
        col_widths = [50, 80, 130, 130, 130, 130]
        for idx, col in enumerate(columns):
            self.table_tree.heading(col, text=col, anchor='center')
            self.table_tree.column(col, width=col_widths[idx], anchor='center')
        
        # Полосы прокрутки для таблицы
        v_scrollbar = ttk.Scrollbar(
            tree_frame, 
            orient="vertical", 
            command=self.table_tree.yview
        )
        h_scrollbar = ttk.Scrollbar(
            tree_frame, 
            orient="horizontal", 
            command=self.table_tree.xview
        )
        self.table_tree.configure(
            yscrollcommand=v_scrollbar.set, 
            xscrollcommand=h_scrollbar.set
        )
        
        # Размещение таблицы
        self.table_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def solve_and_plot(self):
        """
        Основная функция расчета и визуализации результатов.
        """
        try:
            # ==================== ВАЛИДАЦИЯ ВВОДА ====================
            b_str = self.b_entry.get().strip()
            n_str = self.n_entry.get().strip()
            
            if not b_str or not n_str:
                messagebox.showerror("Ошибка", "Введите значения для b и n")
                return
                
            b = float(b_str)
            n = int(n_str)
            
            if b <= 1:
                messagebox.showerror("Ошибка", "b должно быть больше 1")
                return
            if n <= 0:
                messagebox.showerror("Ошибка", "n должно быть положительным целым числом")
                return
            
            # ==================== РАСЧЕТ ПАРАМЕТРОВ ====================
            x0 = 1.0      # Начальная точка
            y0 = 2/3      # Начальное значение
            h = (b - x0) / n  # Шаг интегрирования
            
            # ==================== ТОЧНОЕ РЕШЕНИЕ ====================
            x_exact = np.linspace(x0, b, 1000)
            y_exact = exact_solution(x_exact)
            
            # ==================== ЧИСЛЕННЫЕ МЕТОДЫ ====================
            x_euler, y_euler = euler_method(x0, y0, b, n)
            x_heun, y_heun = heun_method(x0, y0, b, n)
            x_rk4, y_rk4 = rk4_method(x0, y0, b, n)
            
            # ==================== ВЫЧИСЛЕНИЕ ПОГРЕШНОСТЕЙ ====================
            delta_euler, delta_rel_euler, abs_euler, rel_euler = calculate_errors(
                x_exact, y_exact, x_euler, y_euler)
            delta_heun, delta_rel_heun, abs_heun, rel_heun = calculate_errors(
                x_exact, y_exact, x_heun, y_heun)
            delta_rk4, delta_rel_rk4, abs_rk4, rel_rk4 = calculate_errors(
                x_exact, y_exact, x_rk4, y_rk4)
            
            # ==================== ВЫВОД РЕЗУЛЬТАТОВ ====================
            self._display_results(b, n, h, delta_euler, delta_rel_euler,
                                 delta_heun, delta_rel_heun,
                                 delta_rk4, delta_rel_rk4)
            
            # ==================== ВИЗУАЛИЗАЦИЯ ====================
            self._create_plots(x_exact, y_exact, x_euler, y_euler, 
                              x_heun, y_heun, x_rk4, y_rk4,
                              abs_euler, abs_heun, abs_rk4,
                              b, n, h)
            
            # ==================== ОБНОВЛЕНИЕ ТАБЛИЦЫ ====================
            self._update_table(x_euler, y_euler, y_heun, y_rk4)
            
        except ValueError as e:
            messagebox.showerror(
                "Ошибка", 
                "Некорректные данные. Убедитесь, что:\n"
                "1. b - число больше 1\n"
                "2. n - целое положительное число"
            )
        except ZeroDivisionError:
            messagebox.showerror(
                "Ошибка", 
                "Деление на ноль. Проверьте параметры."
            )
        except Exception as e:
            messagebox.showerror(
                "Ошибка", 
                f"Произошла непредвиденная ошибка:\n{str(e)}"
            )
    
    def _display_results(self, b, n, h, delta_e, delta_rel_e,
                         delta_h, delta_rel_h, delta_rk, delta_rel_rk):
        """
        Отображение результатов расчета в текстовом поле.
        """
        self.result_text.delete(1.0, tk.END)
        
        # Заголовок
        self.result_text.insert(tk.END, " " * 30 + "РЕЗУЛЬТАТЫ РАСЧЕТА\n")
        self.result_text.insert(tk.END, "=" * 80 + "\n\n")
        
        # Параметры
        self.result_text.insert(tk.END, f"ПАРАМЕТРЫ РАСЧЕТА:\n")
        self.result_text.insert(tk.END, f"  Начальная точка: x0 = 1.0\n")
        self.result_text.insert(tk.END, f"  Начальное значение: y0 = 2/3 = {2/3:.6f}\n")
        self.result_text.insert(tk.END, f"  Конечная точка: b = {b}\n")
        self.result_text.insert(tk.END, f"  Количество шагов: n = {n}\n")
        self.result_text.insert(tk.END, f"  Шаг интегрирования: h = {h:.6f}\n\n")
        
        # Метод Эйлера
        self.result_text.insert(tk.END, "МЕТОД ЭЙЛЕРА:\n")
        self.result_text.insert(tk.END, f"  Абсолютная погрешность Δ = {format_scientific(delta_e)}\n")
        self.result_text.insert(tk.END, f"  Относительная погрешность δ = {format_scientific(delta_rel_e)}\n\n")
        
        # Метод Хойна
        self.result_text.insert(tk.END, "МЕТОД ХОЙНА:\n")
        self.result_text.insert(tk.END, f"  Абсолютная погрешность Δ = {format_scientific(delta_h)}\n")
        self.result_text.insert(tk.END, f"  Относительная погрешность δ = {format_scientific(delta_rel_h)}\n\n")
        
        # Метод Рунге-Кутты
        self.result_text.insert(tk.END, "МЕТОД РУНГЕ-КУТТЫ 4-го ПОРЯДКА:\n")
        self.result_text.insert(tk.END, f"  Абсолютная погрешность Δ = {format_scientific(delta_rk)}\n")
        self.result_text.insert(tk.END, f"  Относительная погрешность δ = {format_scientific(delta_rel_rk)}\n")
        
        # Сравнение методов
        self.result_text.insert(tk.END, "\n" + "-" * 80 + "\n")
        self.result_text.insert(tk.END, "СРАВНЕНИЕ ТОЧНОСТИ МЕТОДОВ:\n")
        self.result_text.insert(tk.END, f"  1. Метод РК4 (самый точный)  : Δ = {format_scientific(delta_rk)}\n")
        self.result_text.insert(tk.END, f"  2. Метод Хойна               : Δ = {format_scientific(delta_h)}\n")
        self.result_text.insert(tk.END, f"  3. Метод Эйлера              : Δ = {format_scientific(delta_e)}\n")
        
        # Дополнительная информация
        self.result_text.insert(tk.END, "\n" + "-" * 80 + "\n")
        self.result_text.insert(tk.END, "ПРИМЕЧАНИЕ: Погрешности вычислены как максимальные значения\n")
        self.result_text.insert(tk.END, "на всей сетке интегрирования.\n")
    
    def _create_plots(self, x_exact, y_exact, x_euler, y_euler,
                     x_heun, y_heun, x_rk4, y_rk4,
                     abs_euler, abs_heun, abs_rk4, b, n, h):
        """
        Создание графиков решений и погрешностей.
        """
        # Удаляем старые графики
        self.graph_placeholder.destroy()
        for widget in self.graph_frame.winfo_children():
            widget.destroy()
        
        # Создаем новую фигуру с двумя подграфиками
        fig = Figure(figsize=(14, 12), dpi=100)
        
        # ==================== ГРАФИК 1: РЕШЕНИЯ ====================
        ax1 = fig.add_subplot(2, 1, 1)
        
        # Точное решение
        ax1.plot(x_exact, y_exact, 'k-', linewidth=3, 
                label='Точное решение', alpha=0.8)
        
        # Численные методы
        ax1.plot(x_euler, y_euler, 'ro--', 
                linewidth=1.5, markersize=6, 
                label=f'Метод Эйлера (h={h:.4f})')
        ax1.plot(x_heun, y_heun, 'bs--', 
                linewidth=1.5, markersize=6, 
                label=f'Метод Хойна (h={h:.4f})')
        ax1.plot(x_rk4, y_rk4, 'g^--', 
                linewidth=1.5, markersize=6, 
                label=f'Метод РК4 (h={h:.4f})')
        
        # Настройки графика
        ax1.set_xlabel('x', fontsize=12)
        ax1.set_ylabel('y(x)', fontsize=12)
        ax1.set_title(
            f'Решение дифференциального уравнения\n' \
            f'y\' = (y²·ln(x) - y)/x,   y(1)=2/3\n' \
            f'Параметры: b={b}, n={n}, h={h:.4f}', 
            fontsize=14, pad=20
        )
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(loc='best', fontsize=10, framealpha=0.9)
        ax1.set_xlim([1, b])
        
        # ==================== ГРАФИК 2: ПОГРЕШНОСТИ ====================
        ax2 = fig.add_subplot(2, 1, 2)
        
        # Абсолютные погрешности в логарифмическом масштабе
        ax2.semilogy(x_euler, abs_euler, 'ro--', 
                     linewidth=1.5, markersize=6, 
                     label='Метод Эйлера')
        ax2.semilogy(x_heun, abs_heun, 'bs--', 
                     linewidth=1.5, markersize=6, 
                     label='Метод Хойна')
        ax2.semilogy(x_rk4, abs_rk4, 'g^--', 
                     linewidth=1.5, markersize=6, 
                     label='Метод РК4')
        
        # Настройки графика
        ax2.set_xlabel('x', fontsize=12)
        ax2.set_ylabel('Абсолютная погрешность', fontsize=12)
        ax2.set_title(
            'Абсолютные погрешности численных методов\n' \
            '(логарифмическая шкала по оси Y)', 
            fontsize=14, pad=20
        )
        ax2.grid(True, alpha=0.3, linestyle='--', which='both')
        ax2.legend(loc='best', fontsize=10, framealpha=0.9)
        ax2.set_xlim([1, b])
        
        # Автоматическая настройка расположения
        fig.tight_layout()
        
        # Встраиваем график в интерфейс
        canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def _update_table(self, x_vals, y_euler, y_heun, y_rk4):
        """
        Обновление таблицы значений.
        """
        # Очищаем таблицу
        for row in self.table_tree.get_children():
            self.table_tree.delete(row)
        
        # Заполняем таблицу значениями
        for i, x in enumerate(x_vals):
            exact = exact_solution(x)
            self.table_tree.insert("", "end", values=(
                i,                          # Номер узла
                f"{x:.4f}",                 # x_k
                f"{exact:.6f}",             # Точное решение
                f"{y_euler[i]:.6f}",        # Метод Эйлера
                f"{y_heun[i]:.6f}",         # Метод Хойна
                f"{y_rk4[i]:.6f}"           # Метод РК4
            ))


# ==============================================================================
# ТОЧКА ВХОДА ПРОГРАММЫ
# ==============================================================================

def main():
    """
    Основная функция запуска приложения.
    """
    print("=" * 80)
    print("ЛАБОРАТОРНАЯ РАБОТА №1")
    print("Численное решение задачи Коши для обыкновенного дифференциального уравнения")
    print("=" * 80)
    print("Студент: Хлысталова Анастасия")
    print("Группа: z3201")
    print("Дата: 11.12.2025")
    print("=" * 80)
    print("\nДифференциальное уравнение:")
    print("       y²·ln(x) - y")
    print("y' = ————————————————,   y(1) = 2/3")
    print("            x")
    print("\nТочное аналитическое решение:")
    print("y(x) = 1 / (ln(x) + 1 + 0.5*x)")
    print("=" * 80)
    print("\nЗапуск графического интерфейса...")
    
    # Создаем главное окно
    root = tk.Tk()
    
    # Запускаем приложение
    app = NumericalMethodGUI(root)
    
    # Запускаем главный цикл обработки событий
    root.mainloop()


# ==============================================================================
# ЗАПУСК ПРОГРАММЫ
# ==============================================================================

if __name__ == "__main__":
    main()
