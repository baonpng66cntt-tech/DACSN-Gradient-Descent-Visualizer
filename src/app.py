import math
import tkinter as tk
from tkinter import messagebox, filedialog

import customtkinter as ctk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from gradient_descent import (myGD1, myGD_momentum, parse_function, FunctionError, SAMPLES)
from visualizer import (GDVisualizer, DEFAULT_XMIN, DEFAULT_XMAX, BG, CARD, BORDER, TEXT,
                        MUTED, TEAL, PINK, LAVENDER, AMBER, RED)

ctk.set_appearance_mode('dark')

ETA_MIN, ETA_MAX = 0.01, 1.0
BETA_MIN, BETA_MAX, DEFAULT_BETA = 0.0, 0.99, 0.9
ITER_MIN, ITER_MAX, DEFAULT_ITER = 10, 1000, 200
MS_FAST, MS_SLOW = 50, 1500       # ms/bước: thanh trượt phải = nhanh, trái = chậm
DEFAULT_ETA, DEFAULT_MS = 0.1, 700
DOMAIN_LIMIT = 1000.0             # |x| tối đa cho miền
DOMAIN_MIN_WIDTH = 0.5

ALGO_GD, ALGO_MOM = 'GD thường', 'GD + Momentum'
SAMPLE_PLACEHOLDER = 'Chọn hàm mẫu…'

DOMAIN_PRESETS = [('[-3, 3]', -3.0, 3.0), ('[-6, 6]', -6.0, 6.0), ('[-10, 10]', -10.0, 10.0),
                  ('[-2π, 2π]', -2 * math.pi, 2 * math.pi)]
# (nhãn nút, đoạn chèn vào ô nhập). Đoạn kết thúc bằng "()" sẽ đặt con trỏ vào giữa ngoặc.
INSERT_BUTTONS = [('x', 'x'), ('x²', '^2'), ('xⁿ', '^'), ('π', 'pi'),
                  ('sin', 'sin()'), ('cos', 'cos()'), ('exp', 'exp()'), ('|x|', 'abs()'),
                  ('ln', 'ln()'), ('√', 'sqrt()'), ('(', '('), (')', ')')]
STATUS_TEXT = {'converged': 'Hội tụ', 'max_iter': 'Hết vòng lặp', 'diverged': 'Phân kỳ'}

SECONDARY = '#252D40'
SECONDARY_HOVER = '#2F3950'
SEG_SELECTED = '#3A4766'


def speed_to_ms(s):               # s: 0..100
    return MS_SLOW * (MS_FAST / MS_SLOW) ** (s / 100)


def ms_to_speed(ms):
    return 100 * math.log(MS_SLOW / ms) / math.log(MS_SLOW / MS_FAST)


class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BG)
        self.title('Gradient Descent demo: GD thường và Momentum')
        self.geometry('1220x800')
        self.minsize(1060, 700)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._dragging = False
        self._setting_sample = False
        self._func_job = None
        self._applied = None              # (chuỗi hàm, xmin, xmax) đã áp dụng lên đồ thị
        self.func = parse_function(SAMPLES[0][1])
        self.xmin, self.xmax = DEFAULT_XMIN, DEFAULT_XMAX
        self._model_ok = True
        self._runs = (None, None)

        self.func_var = tk.StringVar(value=SAMPLES[0][1])
        self.sample_var = tk.StringVar(value=SAMPLES[0][0])
        self.xmin_var = tk.StringVar(value=f'{DEFAULT_XMIN:g}')
        self.xmax_var = tk.StringVar(value=f'{DEFAULT_XMAX:g}')
        self.x0_var = tk.StringVar(value='-5')
        self.eta_var = tk.StringVar(value=f'{DEFAULT_ETA:.2f}')
        self.beta_var = tk.StringVar(value=f'{DEFAULT_BETA:.2f}')
        self.iter_var = tk.StringVar(value=str(DEFAULT_ITER))
        self.speed_var = tk.StringVar(value=str(DEFAULT_MS))
        self.algo_var = tk.StringVar(value=ALGO_GD)
        self._eta_val = DEFAULT_ETA
        self._beta_val = DEFAULT_BETA
        self._iter_val = DEFAULT_ITER
        self._ms_val = DEFAULT_MS
        self.result_var = tk.StringVar(value='Chưa chạy.')

        self._build_plot()
        self._build_panel()

        self.viz.on_state = self._sync_buttons
        self.viz.on_finish = self._on_finish
        self.func_var.trace_add('write', self._on_func_typed)
        self._refresh_model()
        self._applied = (self.func_var.get().strip(), self.xmin, self.xmax)
        self._apply_x0_preview()
        self._update_beta_visibility()
        self._sync_buttons()

        self.protocol('WM_DELETE_WINDOW', self.on_close)

    # ================= Dựng giao diện =================
    def _build_plot(self):
        card = ctk.CTkFrame(self, fg_color=CARD, border_width=1, border_color=BORDER, corner_radius=16)
        card.grid(row=0, column=1, sticky='nsew', padx=(8, 16), pady=16)

        self.viz = GDVisualizer(self.func, self.xmin, self.xmax, interval=DEFAULT_MS)
        self.canvas = FigureCanvasTkAgg(self.viz.fig, master=card)
        widget = self.canvas.get_tk_widget()
        widget.configure(bg=CARD, highlightthickness=0)    # không để viền trắng quanh đồ thị
        widget.pack(fill='both', expand=True, padx=10, pady=10)
        self.viz.attach(widget)
        self._plot_widget = widget

        self._build_summary(card)

        self.canvas.mpl_connect('button_press_event', self._on_press)
        self.canvas.mpl_connect('motion_notify_event', self._on_motion)
        self.canvas.mpl_connect('button_release_event', self._on_release)
        self.canvas.mpl_connect('resize_event', lambda e: self.viz.refresh())
        self.canvas.draw()

    def _build_summary(self, card):
        """Bảng tóm tắt hai thuật toán (chỉ hiện khi So sánh và đã chạy xong)."""
        self.summary = ctk.CTkFrame(card, fg_color=BG, border_width=1, border_color=BORDER,
                                    corner_radius=12)
        heads = ['Thuật toán', 'Số bước', 'x cuối', 'Cost cuối', 'Trạng thái']
        for c in range(5):
            self.summary.grid_columnconfigure(c, weight=1, uniform='sum')
        self._sum_cells = []
        for r in range(3):
            row = []
            for c in range(5):
                lbl = ctk.CTkLabel(self.summary, text=heads[c] if r == 0 else '', anchor='w',
                                   text_color=MUTED if r == 0 else TEXT,
                                   font=ctk.CTkFont(size=12, weight='bold' if r == 0 else 'normal'))
                lbl.grid(row=r, column=c, sticky='ew', padx=12,
                         pady=(8, 2) if r == 0 else (2, 8 if r == 2 else 2))
                row.append(lbl)
            self._sum_cells.append(row)

    def _show_summary(self, runs):
        rows = sorted((r for r in runs if r is not None), key=lambda r: r.name != 'GD thường')
        for i, run in enumerate(rows, start=1):
            x = run.xs[-1]
            cells = [run.name, str(run.it), f'{x:.4f}', f'{float(self.func.f(x)):.4f}',
                     STATUS_TEXT[run.status]]
            for c, text in enumerate(cells):
                color = RED if (c == 4 and run.status == 'diverged') else TEXT
                self._sum_cells[i][c].configure(text=text, text_color=color)
        self.summary.pack(side='bottom', fill='x', padx=10, pady=(0, 10), before=self._plot_widget)

    def _hide_summary(self):
        self.summary.pack_forget()

    def _build_panel(self):
        panel = ctk.CTkScrollableFrame(self, fg_color=CARD, border_width=1, border_color=BORDER,
                                       corner_radius=16, width=300,
                                       scrollbar_button_color=BORDER,
                                       scrollbar_button_hover_color=MUTED)
        panel.grid(row=0, column=0, sticky='ns', padx=(16, 8), pady=16)

        def pad(**kw):
            return dict(fill='x', padx=14, **kw)

        ctk.CTkLabel(panel, text='Gradient Descent', text_color=TEXT, anchor='w',
                     font=ctk.CTkFont(size=21, weight='bold')).pack(**pad(pady=(14, 0)))
        self.title_func = ctk.CTkLabel(panel, text='', text_color=TEAL, anchor='w', justify='left',
                                       wraplength=250, font=ctk.CTkFont(size=13))
        self.title_func.pack(**pad(pady=(0, 10)))
        ctk.CTkFrame(panel, height=1, fg_color=BORDER).pack(**pad(pady=(0, 10)))

        # --- hàm số ---
        self._caption(panel, 'Hàm số f(x)').pack(**pad())
        self.sample_menu = ctk.CTkOptionMenu(
            panel, values=[s[0] for s in SAMPLES], variable=self.sample_var, command=self.on_sample,
            height=30, corner_radius=8, fg_color=BG, button_color=BORDER,
            button_hover_color=SECONDARY_HOVER, text_color=TEXT, dropdown_fg_color=CARD,
            dropdown_text_color=TEXT, dropdown_hover_color=SECONDARY_HOVER, anchor='w')
        self.sample_menu.pack(**pad(pady=(4, 6)))

        self.func_entry = ctk.CTkEntry(panel, textvariable=self.func_var, height=34, corner_radius=10,
                                       fg_color=BG, border_color=BORDER, text_color=TEXT)
        self.func_entry.pack(**pad(pady=(0, 6)))
        self.func_entry.bind('<Return>', lambda e: self._refresh_model())

        grid = ctk.CTkFrame(panel, fg_color='transparent')
        grid.pack(**pad(pady=(0, 4)))
        for c in range(4):
            grid.grid_columnconfigure(c, weight=1, uniform='ins')
        for i, (label, snippet) in enumerate(INSERT_BUTTONS):
            ctk.CTkButton(grid, text=label, width=10, height=26, corner_radius=7,
                          fg_color=SECONDARY, hover_color=SECONDARY_HOVER, text_color=TEXT,
                          font=ctk.CTkFont(size=12),
                          command=lambda s=snippet: self._insert_snippet(s)
                          ).grid(row=i // 4, column=i % 4, sticky='ew', padx=2, pady=2)

        self._hint(panel, 'Gõ tự nhiên: x^2, 2x, sin x, |x|... Hàm úp (−∞ ở hai đầu) sẽ tự đổi thành −f.'
                   ).pack(**pad(pady=(0, 4)))
        self.func_preview = ctk.CTkLabel(panel, text='', text_color=TEAL, anchor='w', justify='left',
                                         wraplength=250, font=ctk.CTkFont(size=12))
        self.func_preview.pack(**pad())
        self.func_msg = ctk.CTkLabel(panel, text='', text_color=AMBER, anchor='w', justify='left',
                                     wraplength=250, font=ctk.CTkFont(size=11))
        self.func_msg.pack(**pad(pady=(0, 10)))

        # --- miền x ---
        self._caption(panel, 'Miền x').pack(**pad())
        row = ctk.CTkFrame(panel, fg_color='transparent')
        row.pack(**pad(pady=(4, 4)))
        row.grid_columnconfigure((0, 2), weight=1, uniform='dom')
        self.xmin_entry = self._small_entry(row, self.xmin_var, TEXT, width=80)
        self.xmin_entry.grid(row=0, column=0, sticky='ew')
        self._caption(row, 'đến').grid(row=0, column=1, padx=8)
        self.xmax_entry = self._small_entry(row, self.xmax_var, TEXT, width=80)
        self.xmax_entry.grid(row=0, column=2, sticky='ew')
        for e in (self.xmin_entry, self.xmax_entry):
            e.bind('<Return>', lambda ev: self._refresh_model())
            e.bind('<FocusOut>', lambda ev: self._refresh_model())

        row = ctk.CTkFrame(panel, fg_color='transparent')
        row.pack(**pad(pady=(0, 4)))
        for c in range(4):
            row.grid_columnconfigure(c, weight=1, uniform='pre')
        for i, (label, lo, hi) in enumerate(DOMAIN_PRESETS):
            ctk.CTkButton(row, text=label, width=10, height=26, corner_radius=7,
                          fg_color=SECONDARY, hover_color=SECONDARY_HOVER, text_color=TEXT,
                          font=ctk.CTkFont(size=11),
                          command=lambda a=lo, b=hi: self.on_domain_preset(a, b)
                          ).grid(row=0, column=i, sticky='ew', padx=2)
        self.domain_msg = ctk.CTkLabel(panel, text='', text_color=RED, anchor='w', justify='left',
                                       wraplength=250, font=ctk.CTkFont(size=11))
        self.domain_msg.pack(**pad(pady=(0, 10)))

        # --- x0 ---
        self._caption(panel, 'Điểm bắt đầu x₀').pack(**pad())
        self.x0_entry = ctk.CTkEntry(panel, textvariable=self.x0_var, height=34, corner_radius=10,
                                     fg_color=BG, border_color=BORDER, text_color=TEXT)
        self.x0_entry.pack(**pad(pady=(4, 2)))
        self.x0_entry.bind('<Return>', lambda e: self._apply_x0_preview())
        self.x0_entry.bind('<FocusOut>', lambda e: self._on_x0_focus_out())
        self.x0_hint = self._hint(panel, '')
        self.x0_hint.pack(**pad(pady=(0, 10)))

        # --- thuật toán ---
        self._caption(panel, 'Thuật toán').pack(**pad())
        self.algo_seg = ctk.CTkSegmentedButton(
            panel, values=[ALGO_GD, ALGO_MOM], variable=self.algo_var,
            command=lambda v: self._on_algo_change(), height=30, fg_color=BG,
            selected_color=SEG_SELECTED, selected_hover_color=SEG_SELECTED,
            unselected_color=BG, unselected_hover_color=SECONDARY_HOVER, text_color=TEXT)
        self.algo_seg.pack(**pad(pady=(4, 6)))
        self.compare_switch = ctk.CTkSwitch(panel, text='So sánh song song', command=self._on_algo_change,
                                            progress_color=TEAL, text_color=TEXT,
                                            font=ctk.CTkFont(size=12))
        self.compare_switch.pack(**pad(pady=(0, 8)))

        # --- β (chỉ hiện khi dùng Momentum) ---
        self.beta_box = ctk.CTkFrame(panel, fg_color='transparent')
        row = ctk.CTkFrame(self.beta_box, fg_color='transparent')
        row.pack(fill='x')
        self._caption(row, 'Hệ số momentum β').pack(side='left')
        self.beta_entry = self._small_entry(row, self.beta_var, AMBER, width=64)
        self.beta_entry.pack(side='right')
        self.beta_entry.bind('<Return>', lambda e: self._commit_beta())
        self.beta_entry.bind('<FocusOut>', lambda e: self._commit_beta())
        self.beta_slider = ctk.CTkSlider(self.beta_box, from_=BETA_MIN, to=BETA_MAX, number_of_steps=99,
                                         command=self.on_beta, fg_color=BORDER, progress_color=AMBER,
                                         button_color=AMBER, button_hover_color='#FFD1A0')
        self.beta_slider.set(DEFAULT_BETA)
        self.beta_slider.pack(fill='x', pady=(6, 0))
        self._hint(self.beta_box, f'Nhập {BETA_MIN:g} – {BETA_MAX:g}. Càng gần 1, đà càng mạnh.'
                   ).pack(fill='x', pady=(0, 10))

        # --- eta ---
        row = ctk.CTkFrame(panel, fg_color='transparent')
        row.pack(**pad())
        self._caption(row, 'Learning rate η').pack(side='left')
        self.eta_entry = self._small_entry(row, self.eta_var, LAVENDER, width=64)
        self.eta_entry.pack(side='right')
        self.eta_entry.bind('<Return>', lambda e: self._commit_eta())
        self.eta_entry.bind('<FocusOut>', lambda e: self._commit_eta())
        self.eta_slider = ctk.CTkSlider(panel, from_=ETA_MIN, to=ETA_MAX, number_of_steps=99,
                                        command=self.on_eta, fg_color=BORDER,
                                        progress_color=LAVENDER, button_color=LAVENDER,
                                        button_hover_color='#CDB9FF')
        self.eta_slider.set(DEFAULT_ETA)
        self.eta_slider.pack(**pad(pady=(6, 0)))
        self._hint(panel, f'Nhập {ETA_MIN:g} – {ETA_MAX:g} (ngoài khoảng sẽ về {ETA_MIN:g} hoặc {ETA_MAX:g}).'
                   ).pack(**pad(pady=(0, 10)))

        # --- số vòng lặp tối đa ---
        row = ctk.CTkFrame(panel, fg_color='transparent')
        row.pack(**pad())
        self._caption(row, 'Số vòng lặp tối đa').pack(side='left')
        self.iter_entry = self._small_entry(row, self.iter_var, TEXT, width=64)
        self.iter_entry.pack(side='right')
        self.iter_entry.bind('<Return>', lambda e: self._commit_iter())
        self.iter_entry.bind('<FocusOut>', lambda e: self._commit_iter())
        self._hint(panel, f'Nhập {ITER_MIN} – {ITER_MAX}. Dừng sớm khi |grad| và bước đi đều < 0.001.'
                   ).pack(**pad(pady=(2, 10)))

        # --- tốc độ ---
        row = ctk.CTkFrame(panel, fg_color='transparent')
        row.pack(**pad())
        self._caption(row, 'Tốc độ (ms/bước)').pack(side='left')
        self.speed_entry = self._small_entry(row, self.speed_var, TEAL, width=64)
        self.speed_entry.pack(side='right')
        self.speed_entry.bind('<Return>', lambda e: self._commit_speed())
        self.speed_entry.bind('<FocusOut>', lambda e: self._commit_speed())
        self.speed_slider = ctk.CTkSlider(panel, from_=0, to=100, command=self.on_speed,
                                          fg_color=BORDER, progress_color=TEAL,
                                          button_color=TEAL, button_hover_color='#A6F0E3')
        self.speed_slider.set(ms_to_speed(DEFAULT_MS))
        self.speed_slider.pack(**pad(pady=(6, 0)))
        self._hint(panel, f'Nhập {MS_FAST} – {MS_SLOW} (ngoài khoảng sẽ về {MS_FAST} hoặc {MS_SLOW}).'
                   ).pack(**pad(pady=(0, 12)))

        # --- nút ---
        self.btn_start = self._button(panel, 'Start', self.on_start, primary=True)
        self.btn_start.pack(**pad(pady=(0, 8)))

        row = self._button_row(panel)
        self.btn_pause = self._button(row, 'Pause', self.on_pause_resume)
        self.btn_next = self._button(row, 'Next step', self.on_next)
        self.btn_pause.grid(row=0, column=0, sticky='ew', padx=(0, 4))
        self.btn_next.grid(row=0, column=1, sticky='ew', padx=(4, 0))

        row = self._button_row(panel)
        self.btn_reset = self._button(row, 'Reset', self.on_reset)
        self.btn_gif = self._button(row, 'Lưu GIF', self.on_save)
        self.btn_reset.grid(row=0, column=0, sticky='ew', padx=(0, 4))
        self.btn_gif.grid(row=0, column=1, sticky='ew', padx=(4, 0))

        # --- kết quả ---
        self._caption(panel, 'Kết quả').pack(**pad(pady=(12, 4)))
        box = ctk.CTkFrame(panel, fg_color=BG, border_width=1, border_color=BORDER,
                           corner_radius=12, height=150)
        box.pack(**pad(pady=(0, 14)))
        box.pack_propagate(False)
        ctk.CTkLabel(box, textvariable=self.result_var, text_color=TEXT, anchor='nw',
                     justify='left', wraplength=220, font=ctk.CTkFont(size=13)
                     ).pack(fill='both', expand=True, padx=12, pady=10)


    @staticmethod
    def _caption(parent, text):
        return ctk.CTkLabel(parent, text=text, text_color=MUTED, anchor='w',
                            font=ctk.CTkFont(size=12))

    @staticmethod
    def _hint(parent, text):
        return ctk.CTkLabel(parent, text=text, text_color=MUTED, anchor='w', justify='left',
                            wraplength=250, font=ctk.CTkFont(size=11))

    @staticmethod
    def _small_entry(parent, var, color, width):
        return ctk.CTkEntry(parent, textvariable=var, width=width, height=28, corner_radius=8,
                            justify='center', fg_color=BG, border_color=BORDER, text_color=color)

    @staticmethod
    def _button_row(panel):
        row = ctk.CTkFrame(panel, fg_color='transparent')
        row.pack(fill='x', padx=14, pady=(0, 8))
        row.grid_columnconfigure((0, 1), weight=1, uniform='btn')
        return row

    @staticmethod
    def _button(parent, text, command, primary=False):
        return ctk.CTkButton(
            parent, text=text, command=command, height=36, corner_radius=10,
            fg_color=PINK if primary else SECONDARY,
            hover_color='#FF7AA3' if primary else SECONDARY_HOVER,
            text_color=BG if primary else TEXT, text_color_disabled=MUTED,
            border_width=0 if primary else 1, border_color=BORDER,
            font=ctk.CTkFont(size=13, weight='bold' if primary else 'normal'))

    # ================= Hàm số và miền x =================
    def _on_func_typed(self, *_):
        if self._setting_sample:
            return
        self.sample_var.set(SAMPLE_PLACEHOLDER)
        if self._func_job is not None:
            self.after_cancel(self._func_job)
        self._func_job = self.after(400, self._refresh_model)

    def _insert_snippet(self, snippet):
        e = self.func_entry
        try:
            pos = e.index('insert')
        except Exception:
            pos = len(e.get())
        e.insert(pos, snippet)
        e.icursor(pos + len(snippet) - (1 if snippet.endswith('()') else 0))
        e.focus_set()

    def on_sample(self, label):
        for name, text, lo, hi in SAMPLES:
            if name == label:
                break
        else:
            return
        self._setting_sample = True
        self.func_var.set(text)
        self._setting_sample = False
        self.xmin_var.set(f'{lo:g}')
        self.xmax_var.set(f'{hi:g}')
        self.x0_var.set(f'{round(0.83 * lo, 2):g}')
        self._refresh_model()

    def on_domain_preset(self, lo, hi):
        self.xmin_var.set(f'{lo:.4g}')
        self.xmax_var.set(f'{hi:.4g}')
        self._refresh_model()

    def _read_domain(self):
        """Trả (lo, hi) nếu hợp lệ, ngược lại None và hiện lỗi dưới ô nhập."""
        msg = ''
        try:
            lo = self._to_float(self.xmin_var.get())
            hi = self._to_float(self.xmax_var.get())
        except ValueError:
            lo = hi = None
            msg = 'x min và x max phải là số.'
        if not msg and lo >= hi:
            msg = 'x min phải nhỏ hơn x max.'
        elif not msg and hi - lo < DOMAIN_MIN_WIDTH:
            msg = f'Miền quá hẹp (tối thiểu {DOMAIN_MIN_WIDTH:g}).'
        elif not msg and (abs(lo) > DOMAIN_LIMIT or abs(hi) > DOMAIN_LIMIT):
            msg = f'Miền tối đa là ±{DOMAIN_LIMIT:g}.'
        self.domain_msg.configure(text=msg)
        for e in (self.xmin_entry, self.xmax_entry):
            e.configure(border_color=RED if msg else BORDER)
        return None if msg else (lo, hi)

    def _read_function(self):
        """Đọc ô hàm số, cập nhật xem trước và thông báo. Trả Func hoặc None."""
        text = self.func_var.get().strip()
        try:
            func = parse_function(text)
        except FunctionError as e:
            self.func_preview.configure(text='')
            self.func_msg.configure(text=str(e), text_color=RED)
            self.func_entry.configure(border_color=RED)
            return None
        self.func_entry.configure(border_color=BORDER)
        self.func_preview.configure(text=f"f(x) = {func.pretty}\nf'(x) = {func.dpretty}")
        if func.flipped:
            self.func_msg.configure(text='Hàm có hệ số âm (đi xuống −∞), đã tự lật dấu: f → −f.',
                                    text_color=AMBER)
        else:
            self.func_msg.configure(text='')
        return func

    def _refresh_model(self):
        """Đọc lại hàm và miền; nếu cả hai hợp lệ và có đổi thì vẽ lại đồ thị."""
        if self._func_job is not None:
            self.after_cancel(self._func_job)
            self._func_job = None
        func = self._read_function()
        dom = self._read_domain()
        ok = func is not None and dom is not None
        if ok:
            xs = np.linspace(dom[0], dom[1], 200)
            if not np.isfinite(func.f(xs)).any():
                self.func_msg.configure(text='Hàm không xác định trong miền x này.', text_color=RED)
                self.func_entry.configure(border_color=RED)
                ok = False
        self._model_ok = ok
        if ok:
            key = (self.func_var.get().strip(), dom[0], dom[1])
            if key != self._applied:
                self._applied = key
                self.func = func
                self.xmin, self.xmax = dom
                self.viz.set_function(func, dom[0], dom[1])
                self.title_func.configure(text=self._short_title())
                self.result_var.set('Chưa chạy.')
                self._hide_summary()
                self._apply_x0_preview()
        self._sync_buttons()

    def _short_title(self):
        s = 'f(x) = ' + self.func.pretty
        return s if len(s) <= 60 else s[:57] + '…'

    # ================= Đọc đầu vào =================
    def _eta(self):
        return self._eta_val

    def _interval(self):
        return self._ms_val

    @staticmethod
    def _to_float(text):
        v = float(text.strip().replace(',', '.'))
        if not math.isfinite(v):
            raise ValueError
        return v

    def _parse_x0(self):
        """Đọc x₀, ép vào miền x hiện tại và ghi lại giá trị đã ép vào ô nhập."""
        try:
            x0 = self._to_float(self.x0_var.get())
        except ValueError:
            raise ValueError('x₀ phải là số.')
        clamped = min(max(x0, self.xmin), self.xmax)
        if clamped != x0 or self.x0_var.get().strip() != f'{clamped:g}':
            self.x0_var.set(f'{clamped:g}')
        return clamped

    def _on_x0_focus_out(self):
        if self.viz.has_run:                # đang có lượt chạy: chỉ chuẩn hóa ô nhập, không reset
            try:
                self._parse_x0()
            except ValueError:
                pass
        else:
            self._apply_x0_preview()

    def _commit_eta(self):
        try:
            v = self._to_float(self.eta_var.get())
        except ValueError:
            v = self._eta_val               # nhập sai: giữ giá trị cũ
        v = round(min(max(v, ETA_MIN), ETA_MAX), 4)
        self._eta_val = v
        self.eta_var.set(f'{v:g}')
        self.eta_slider.set(v)
        self.viz.set_eta_preview(v)

    def _commit_beta(self):
        try:
            v = self._to_float(self.beta_var.get())
        except ValueError:
            v = self._beta_val
        v = round(min(max(v, BETA_MIN), BETA_MAX), 4)
        self._beta_val = v
        self.beta_var.set(f'{v:g}')
        self.beta_slider.set(v)

    def _commit_iter(self):
        try:
            v = int(round(self._to_float(self.iter_var.get())))
        except ValueError:
            v = self._iter_val
        v = min(max(v, ITER_MIN), ITER_MAX)
        self._iter_val = v
        self.iter_var.set(str(v))

    def _commit_speed(self):
        try:
            v = self._to_float(self.speed_var.get())
        except ValueError:
            v = self._ms_val
        ms = int(round(min(max(v, MS_FAST), MS_SLOW)))
        self._ms_val = ms
        self.speed_var.set(str(ms))
        self.speed_slider.set(ms_to_speed(ms))
        self.viz.interval = ms

    def _apply_x0_preview(self):
        """Hiện chấm + tiếp tuyến tại x₀ trong ô nhập (nếu hợp lệ)."""
        self.x0_hint.configure(
            text=f'Nhập từ {self.xmin:.4g} đến {self.xmax:.4g}, hoặc click / kéo thả trên đồ thị rồi bấm Start.')
        try:
            x0 = self._parse_x0()
        except ValueError:
            self.viz.clear()
            return
        self.viz.show_point(x0, self._eta())

    # ================= Slider / công tắc =================
    def on_eta(self, value):
        self._eta_val = round(value, 2)
        self.eta_var.set(f'{self._eta_val:.2f}')
        self.viz.set_eta_preview(self._eta_val)        # chỉ đổi mũi tên khi chưa chạy

    def on_beta(self, value):
        self._beta_val = round(value, 2)
        self.beta_var.set(f'{self._beta_val:.2f}')

    def on_speed(self, value):
        self._ms_val = int(round(speed_to_ms(value)))
        self.speed_var.set(str(self._ms_val))
        self.viz.interval = self._ms_val               # đổi tốc độ ngay cả khi đang chạy

    def _on_algo_change(self):
        self._update_beta_visibility()                 # thuật toán/So sánh áp dụng từ lần Start sau

    def _update_beta_visibility(self):
        show = self.algo_var.get() == ALGO_MOM or bool(self.compare_switch.get())
        if show:
            self.beta_box.pack(fill='x', padx=14, after=self.compare_switch)
        else:
            self.beta_box.pack_forget()

    # ================= Chạy / điều khiển =================
    def _launch(self, autoplay):
        self._commit_eta()
        self._commit_beta()
        self._commit_iter()
        self._commit_speed()
        self._refresh_model()                          # chắc chắn hàm/miền mới nhất đã được áp dụng
        if not self._model_ok:
            messagebox.showerror('Lỗi nhập liệu', 'Hàm số hoặc miền x chưa hợp lệ, xem thông báo đỏ ở bảng bên trái.')
            return False
        try:
            x0 = self._parse_x0()
        except ValueError as e:
            messagebox.showerror('Lỗi nhập liệu', str(e))
            return False
        eta, beta = self._eta(), self._beta_val
        mom_primary = self.algo_var.get() == ALGO_MOM
        compare = bool(self.compare_switch.get())
        kw = dict(max_iter=self._iter_val, xmin=self.xmin, xmax=self.xmax)

        def gd():
            return myGD1(self.func, eta, x0, **kw)

        def mom():
            return myGD_momentum(self.func, eta, beta, x0, **kw)

        primary = mom() if mom_primary else gd()
        secondary = (gd() if mom_primary else mom()) if compare else None
        self._runs = (primary, secondary)
        self._hide_summary()
        self.viz.interval = self._interval()
        self.viz.load(primary, secondary, eta, beta if (mom_primary or compare) else None, x0)
        self.result_var.set('Đang chạy…' if autoplay else 'Chạy từng bước…')
        if autoplay:
            self.viz.resume()
        else:
            self.viz.step()
        return True

    def on_start(self):
        self._launch(autoplay=True)

    def on_pause_resume(self):
        if self.viz.is_playing:
            self.viz.pause()
        else:
            self.viz.resume()

    def on_next(self):
        if self.viz.has_run:
            self.viz.step()
        else:
            self._launch(autoplay=False)       # chưa chạy: nạp rồi đi bước đầu tiên

    def on_reset(self):
        self.viz.stop()
        self._runs = (None, None)
        self.result_var.set('Chưa chạy.')
        self._hide_summary()
        self._apply_x0_preview()

    def _on_finish(self):
        primary, secondary = self._runs
        if primary is None:
            return
        if secondary is not None:
            self._show_summary((primary, secondary))
            self.result_var.set('So sánh xong. Xem bảng tóm tắt bên dưới đồ thị.')
            return
        x = primary.xs[-1]
        if primary.status == 'diverged':
            self.result_var.set(f'Phân kỳ: chấm chạm biên miền x [{self.xmin:.4g}, {self.xmax:.4g}] '
                                f'sau {primary.it} vòng.\nThử giảm η hoặc mở rộng miền x.')
            return
        text = f'x* = {x:.6f}\ncost = {float(self.func.f(x)):.6f}\n{primary.it} vòng lặp'
        if primary.status == 'max_iter':
            text += f'\nDừng vì hết {self._iter_val} vòng, chưa hội tụ hẳn.'
        self.result_var.set(text)

    def _sync_buttons(self):
        has = self.viz.has_run
        finished = self.viz.finished
        playing = self.viz.is_playing
        self.btn_start.configure(state='normal' if self._model_ok else 'disabled')
        self.btn_pause.configure(text='Pause' if playing else 'Resume',
                                 state='normal' if (has and not finished) else 'disabled')
        self.btn_next.configure(state='disabled' if (finished or not self._model_ok) else 'normal')
        self.btn_gif.configure(state='normal' if has else 'disabled')

    # ================= Click / kéo thả chọn điểm =================
    def _x_from_event(self, event):
        x = self.viz.ax.transData.inverted().transform((event.x, event.y))[0]
        return round(min(max(x, self.viz.xmin), self.viz.xmax), 3)

    def _pick(self, x):
        self.x0_var.set(f'{x:g}')
        self._runs = (None, None)
        self._hide_summary()
        self.viz.show_point(x, self._eta())
        self.result_var.set(f'Đã chọn x₀ = {x:g}.\nBấm Start để chạy.')

    def _on_press(self, event):
        if event.button != 1 or event.inaxes is not self.viz.ax:
            return
        self._dragging = True
        self._pick(self._x_from_event(event))

    def _on_motion(self, event):
        if self._dragging and event.x is not None:
            self._pick(self._x_from_event(event))

    def _on_release(self, event):
        if not self._dragging:
            return
        self._dragging = False
        if event.x is not None:
            self._pick(self._x_from_event(event))

    # ================= Lưu GIF =================
    def on_save(self):
        if not self.viz.has_run:
            messagebox.showinfo('Chưa có dữ liệu', 'Hãy bấm Start (hoặc click lên đồ thị) trước.')
            return
        path = filedialog.asksaveasfilename(defaultextension='.gif', filetypes=[('GIF', '*.gif')])
        if not path:
            return
        old_text = self.result_var.get()

        def progress(k, total):
            if k % 5 == 0 or k == total:
                self.result_var.set(f'Đang lưu GIF… {k}/{total}')
                self.update_idletasks()

        try:
            self.viz.save_gif(path, progress)
            self.result_var.set(old_text)
            messagebox.showinfo('Xong', f'Đã lưu: {path}')
        except Exception as e:
            self.result_var.set(old_text)
            messagebox.showerror('Không lưu được', str(e))

    def on_close(self):
        self.viz.stop()
        self.destroy()


if __name__ == '__main__':
    App().mainloop()
