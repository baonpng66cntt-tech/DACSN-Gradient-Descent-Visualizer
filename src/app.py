import math
import tkinter as tk
from tkinter import messagebox, filedialog

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from gradient_descent import myGD1, cost
from visualizer import (GDVisualizer, BG, CARD, BORDER, TEXT, MUTED,
                        TEAL, PINK, LAVENDER, XMIN, XMAX)

ctk.set_appearance_mode('dark')

ETA_MIN, ETA_MAX = 0.01, 1.0
MS_FAST, MS_SLOW = 50, 1500       # ms/bước: thanh trượt phải = nhanh, trái = chậm
DEFAULT_ETA, DEFAULT_MS = 0.1, 700

SECONDARY = '#252D40'
SECONDARY_HOVER = '#2F3950'


def speed_to_ms(s):               # s: 0..100
    return MS_SLOW * (MS_FAST / MS_SLOW) ** (s / 100)


def ms_to_speed(ms):
    return 100 * math.log(MS_SLOW / ms) / math.log(MS_SLOW / MS_FAST)


class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BG)
        self.title('Gradient Descent demo: f(x) = x² + 5 sin(x)')
        self.geometry('1080x720')
        self.minsize(920, 680)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._dragging = False
        self._last_it = 0
        self.x0_var = tk.StringVar(value='-5')
        self.eta_var = tk.StringVar(value=f'{DEFAULT_ETA:.2f}')
        self.speed_var = tk.StringVar(value=str(DEFAULT_MS))
        self._eta_val = DEFAULT_ETA
        self._ms_val = DEFAULT_MS
        self.result_var = tk.StringVar(value='Chưa chạy.')

        self._build_plot()
        self._build_panel()

        self.viz.on_state = self._sync_buttons
        self.viz.on_finish = self._on_finish
        self._apply_x0_preview()
        self._sync_buttons()

        self.protocol('WM_DELETE_WINDOW', self.on_close)

    # ================= Dựng giao diện =================
    def _build_plot(self):
        card = ctk.CTkFrame(self, fg_color=CARD, border_width=1, border_color=BORDER, corner_radius=16)
        card.grid(row=0, column=1, sticky='nsew', padx=(8, 16), pady=16)

        self.viz = GDVisualizer(interval=DEFAULT_MS)
        self.canvas = FigureCanvasTkAgg(self.viz.fig, master=card)
        widget = self.canvas.get_tk_widget()
        widget.configure(bg=CARD, highlightthickness=0)    # không để viền trắng quanh đồ thị
        widget.pack(fill='both', expand=True, padx=10, pady=10)
        self.viz.attach(widget)

        self.canvas.mpl_connect('button_press_event', self._on_press)
        self.canvas.mpl_connect('motion_notify_event', self._on_motion)
        self.canvas.mpl_connect('button_release_event', self._on_release)
        self.canvas.mpl_connect('resize_event', lambda e: self.viz.refresh())
        self.canvas.draw()

    def _build_panel(self):
        panel = ctk.CTkFrame(self, fg_color=CARD, border_width=1, border_color=BORDER,
                             corner_radius=16, width=270)
        panel.grid(row=0, column=0, sticky='ns', padx=(16, 8), pady=16)
        panel.pack_propagate(False)

        def pad(**kw):
            return dict(fill='x', padx=18, **kw)

        ctk.CTkLabel(panel, text='Gradient Descent', text_color=TEXT, anchor='w',
                     font=ctk.CTkFont(size=21, weight='bold')).pack(**pad(pady=(18, 0)))
        ctk.CTkLabel(panel, text='f(x) = x² + 5 sin(x)', text_color=TEAL, anchor='w',
                     font=ctk.CTkFont(size=13)).pack(**pad(pady=(0, 12)))
        ctk.CTkFrame(panel, height=1, fg_color=BORDER).pack(**pad(pady=(0, 12)))

        # --- x0 ---
        self._caption(panel, 'Điểm bắt đầu x₀').pack(**pad())
        self.x0_entry = ctk.CTkEntry(panel, textvariable=self.x0_var, height=34, corner_radius=10,
                                     fg_color=BG, border_color=BORDER, text_color=TEXT)
        self.x0_entry.pack(**pad(pady=(4, 2)))
        self.x0_entry.bind('<Return>', lambda e: self._apply_x0_preview())
        self.x0_entry.bind('<FocusOut>', lambda e: self._on_x0_focus_out())
        self._hint(panel, f'Nhập từ {XMIN:g} đến {XMAX:g} (thấp hơn về {XMIN:g}, cao hơn về {XMAX:g}), '
                          'hoặc click / kéo thả trên đồ thị rồi bấm Start.').pack(**pad(pady=(0, 12)))

        # --- eta ---
        row = ctk.CTkFrame(panel, fg_color='transparent')
        row.pack(**pad())
        self._caption(row, 'Learning rate η').pack(side='left')
        self.eta_entry = ctk.CTkEntry(row, textvariable=self.eta_var, width=64, height=28,
                                      corner_radius=8, justify='center', fg_color=BG,
                                      border_color=BORDER, text_color=LAVENDER)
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
                   ).pack(**pad(pady=(0, 12)))

        # --- tốc độ ---
        row = ctk.CTkFrame(panel, fg_color='transparent')
        row.pack(**pad())
        self._caption(row, 'Tốc độ (ms/bước)').pack(side='left')
        self.speed_entry = ctk.CTkEntry(row, textvariable=self.speed_var, width=64, height=28,
                                        corner_radius=8, justify='center', fg_color=BG,
                                        border_color=BORDER, text_color=TEAL)
        self.speed_entry.pack(side='right')
        self.speed_entry.bind('<Return>', lambda e: self._commit_speed())
        self.speed_entry.bind('<FocusOut>', lambda e: self._commit_speed())
        self.speed_slider = ctk.CTkSlider(panel, from_=0, to=100, command=self.on_speed,
                                          fg_color=BORDER, progress_color=TEAL,
                                          button_color=TEAL, button_hover_color='#A6F0E3')
        self.speed_slider.set(ms_to_speed(DEFAULT_MS))
        self.speed_slider.pack(**pad(pady=(6, 0)))
        self._hint(panel, f'Nhập {MS_FAST} – {MS_SLOW} (ngoài khoảng sẽ về {MS_FAST} hoặc {MS_SLOW}).'
                   ).pack(**pad(pady=(0, 14)))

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
        self._caption(panel, 'Kết quả').pack(**pad(pady=(14, 4)))
        box = ctk.CTkFrame(panel, fg_color=BG, border_width=1, border_color=BORDER, corner_radius=12)
        box.pack(fill='both', expand=True, padx=18, pady=(0, 18))
        ctk.CTkLabel(box, textvariable=self.result_var, text_color=TEXT, anchor='nw',
                     justify='left', wraplength=200, font=ctk.CTkFont(size=13)
                     ).pack(fill='both', expand=True, padx=12, pady=10)

    @staticmethod
    def _caption(parent, text):
        return ctk.CTkLabel(parent, text=text, text_color=MUTED, anchor='w',
                            font=ctk.CTkFont(size=12))

    @staticmethod
    def _hint(parent, text):
        return ctk.CTkLabel(parent, text=text, text_color=MUTED, anchor='w', justify='left',
                            wraplength=232, font=ctk.CTkFont(size=11))

    @staticmethod
    def _button_row(panel):
        row = ctk.CTkFrame(panel, fg_color='transparent')
        row.pack(fill='x', padx=18, pady=(0, 8))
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
        """Đọc x₀, ép về [-6, 6] nếu vượt khoảng và ghi lại giá trị đã ép vào ô nhập."""
        try:
            x0 = self._to_float(self.x0_var.get())
        except ValueError:
            raise ValueError('x₀ phải là số.')
        clamped = min(max(x0, XMIN), XMAX)
        if clamped != x0 or self.x0_var.get().strip() != f'{clamped:g}':
            self.x0_var.set(f'{clamped:g}')
        return clamped

    def _on_x0_focus_out(self):
        if self.viz.x:                      # đang có lượt chạy: chỉ chuẩn hóa ô nhập, không reset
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
        try:
            x0 = self._parse_x0()
        except ValueError:
            self.viz.clear()
            return
        self.viz.show_point(x0, self._eta())

    # ================= Slider =================
    def on_eta(self, value):
        self._eta_val = round(value, 2)
        self.eta_var.set(f'{self._eta_val:.2f}')
        self.viz.set_eta_preview(self._eta_val)        # chỉ đổi mũi tên khi chưa chạy

    def on_speed(self, value):
        self._ms_val = int(round(speed_to_ms(value)))
        self.speed_var.set(str(self._ms_val))
        self.viz.interval = self._ms_val               # đổi tốc độ ngay cả khi đang chạy

    # ================= Chạy / điều khiển =================
    def _launch(self, autoplay):
        self._commit_eta()
        self._commit_speed()
        try:
            x0 = self._parse_x0()
        except ValueError as e:
            messagebox.showerror('Lỗi nhập liệu', str(e))
            return False
        eta = self._eta()
        x, it = myGD1(eta, x0)
        self._last_it = it
        self.viz.interval = self._interval()
        self.viz.load(x, eta, x0)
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
        if self.viz.x:
            self.viz.step()
        else:
            self._launch(autoplay=False)       # chưa chạy: nạp rồi đi bước đầu tiên

    def on_reset(self):
        self.viz.stop()
        self.result_var.set('Chưa chạy.')
        self._apply_x0_preview()

    def _on_finish(self):
        xs = self.viz.x
        self.result_var.set(f'x* = {xs[-1]:.6f}\ncost = {cost(xs[-1]):.6f}\n{self._last_it} vòng lặp')

    def _sync_buttons(self):
        has = bool(self.viz.x)
        finished = has and self.viz.t >= self.viz.n
        playing = self.viz.is_playing
        self.btn_pause.configure(text='Pause' if playing else 'Resume',
                                 state='normal' if (has and not finished) else 'disabled')
        self.btn_next.configure(state='disabled' if finished else 'normal')
        self.btn_gif.configure(state='normal' if has else 'disabled')

    # ================= Click / kéo thả chọn điểm =================
    def _x_from_event(self, event):
        x = self.viz.ax.transData.inverted().transform((event.x, event.y))[0]
        return round(min(max(x, XMIN), XMAX), 3)

    def _pick(self, x):
        self.x0_var.set(f'{x:g}')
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
        if not self.viz.x:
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
