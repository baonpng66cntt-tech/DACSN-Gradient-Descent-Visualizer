import io
import time

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch

from gradient_descent import cost, grad

# ---------- Bảng màu (app.py dùng chung) ----------
BG = '#131720'        # nền cửa sổ / vùng vẽ (lớp tối sâu)
CARD = '#1B2130'      # panel, thẻ chứa đồ thị (lớp nhỉnh hơn)
BORDER = '#2A3346'    # viền mảnh
TEXT = '#E6E9F2'
MUTED = '#8B94A9'
TEAL = '#7EE0CF'      # đường cong
PINK = '#FF8FB1'      # chấm + mũi tên
LAVENDER = '#B79CFF'  # tiếp tuyến

XMIN, XMAX = -6.0, 6.0
YMIN, YMAX = -8.0, 42.0
TANGENT_HALF_PX = 70  # nửa chiều dài tiếp tuyến (tính theo pixel màn hình)


class GDVisualizer:
    """Vẽ f(x): 1 chấm trượt mượt dọc đường cong, kèm tiếp tuyến và mũi tên bước kế tiếp.

    Trạng thái chạy được điều khiển bằng: load / resume / pause / step / clear / show_point.
    Cần gọi attach(tk_widget) một lần để có vòng lặp thời gian (dùng after của Tk).
    """

    def __init__(self, interval=700):
        self.fig = Figure(figsize=(7, 5), dpi=100, facecolor=CARD)
        self.ax = self.fig.add_subplot(111)
        self.interval = interval        # ms cho mỗi bước GD
        self.on_state = None            # callback khi trạng thái chạy/dừng đổi
        self.on_finish = None           # callback khi chạy xong bước cuối

        self.x = []                     # dãy điểm từ myGD1
        self.t = 0.0                    # vị trí hiện tại, tính theo "số bước" (thực)
        self.eta = 0.1
        self.target = None              # t đích đang chạy tới (None = đang dừng)
        self.autoplay = False           # True: chạy liên tục; False: chạy 1 bước rồi dừng
        self._preview = None            # (x0, eta) khi chỉ hiện điểm chọn
        self._tk = None
        self._job = None
        self._last = 0.0

        self._build_axes()

    # ---------- Dựng khung tĩnh ----------
    def _build_axes(self):
        ax = self.ax
        self.fig.subplots_adjust(left=0.085, right=0.965, top=0.90, bottom=0.14)
        ax.set_facecolor(BG)
        for sp in ax.spines.values():
            sp.set_color(BORDER)
        ax.tick_params(colors=MUTED, labelsize=9, length=3, color=BORDER)
        ax.grid(True, color=BORDER, alpha=0.6, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(XMIN, XMAX)
        ax.set_ylim(YMIN, YMAX)

        xs = np.linspace(XMIN, XMAX, 600)
        ys = cost(xs)
        for lw, a in ((9, 0.06), (5, 0.10)):          # quầng sáng nhẹ quanh đường cong
            ax.plot(xs, ys, color=TEAL, lw=lw, alpha=a, solid_capstyle='round', zorder=2)
        ax.plot(xs, ys, color=TEAL, lw=2.2, zorder=2)

        self.tangent, = ax.plot([], [], color=LAVENDER, lw=2.2, solid_capstyle='round', zorder=3)
        self.drop, = ax.plot([], [], ':', color=MUTED, lw=1.1, zorder=3)
        self.ghost, = ax.plot([], [], 'o', ms=9, mfc='none', mec=PINK, mew=1.4, alpha=0.8, zorder=4)
        self.arrow = FancyArrowPatch((0, 0), (0, 0), arrowstyle='-|>', mutation_scale=16,
                                     color=PINK, lw=2, alpha=0.95, zorder=4)
        self.arrow.set_visible(False)
        ax.add_patch(self.arrow)

        self.halo1, = ax.plot([], [], 'o', ms=26, color=PINK, alpha=0.12, mew=0, zorder=5)
        self.halo2, = ax.plot([], [], 'o', ms=17, color=PINK, alpha=0.25, mew=0, zorder=5)
        self.dot, = ax.plot([], [], 'o', ms=9, mfc=PINK, mec='#FFE3EC', mew=1.2, zorder=6)

        self.xlabel = ax.set_xlabel('', color=MUTED, fontsize=9.5, labelpad=8)
        self._set_title()
        self.xlabel.set_text('Click hoặc kéo thả trên đồ thị để chọn điểm bắt đầu')

    def _set_title(self, x0=None, eta=None):
        s = r'$f(x) = x^2 + 5\sin(x)$'
        if x0 is not None:
            s += rf'    ·    $x_0 = {x0:g}$    ·    $\eta = {eta:.2f}$'
        self.ax.set_title(s, color=TEXT, fontsize=11, pad=10)

    # ---------- Kết nối vòng lặp thời gian ----------
    def attach(self, tk_widget):
        self._tk = tk_widget

    @property
    def n(self):
        return max(len(self.x) - 1, 0)

    @property
    def is_playing(self):
        return self.autoplay and self.target is not None

    # ---------- Vẽ ----------
    def _redraw(self):
        self.fig.canvas.draw_idle()

    def _tangent_ends(self, x, y, m):
        """Hai đầu tiếp tuyến, độ dài cố định theo pixel dù độ dốc thế nào."""
        bb = self.ax.bbox
        px_x = bb.width / (XMAX - XMIN)
        px_y = bb.height / (YMAX - YMIN)
        vx, vy = px_x, m * px_y
        length = np.hypot(vx, vy)
        ux, uy = vx / length, vy / length
        dx = ux * TANGENT_HALF_PX / px_x
        dy = uy * TANGENT_HALF_PX / px_y
        return [x - dx, x + dx], [y - dy, y + dy]

    def _hide_step(self):
        self.arrow.set_visible(False)
        self.drop.set_data([], [])
        self.ghost.set_data([], [])

    def _hide_all(self):
        self._hide_step()
        for a in (self.dot, self.halo1, self.halo2, self.tangent):
            a.set_data([], [])

    def _draw_state(self, px, start=None, nxt=None, prefix=''):
        py, m = cost(px), grad(px)
        for a in (self.dot, self.halo1, self.halo2):
            a.set_data([px], [py])
        self.tangent.set_data(*self._tangent_ends(px, py, m))

        if start is not None and nxt is not None and abs(nxt - start) > 1e-4:
            sy, ny = cost(start), cost(nxt)
            self.arrow.set_positions((start, sy), (nxt, sy))
            self.arrow.set_visible(True)
            self.drop.set_data([nxt, nxt], [sy, ny])
            self.ghost.set_data([nxt], [ny])
        else:
            self._hide_step()

        self.xlabel.set_text(f'{prefix}x = {px:.3f}    cost = {py:.3f}    grad = {m:.4f}')

    def _render_t(self, t=None, redraw=True):
        t = self.t if t is None else t
        n = self.n
        if t >= n:
            s, f = n - 1, 1.0
            start = nxt = None                       # đã hội tụ: không còn bước kế
        else:
            s = int(t)
            f = t - s
            start, nxt = self.x[s], self.x[s + 1]
        e = f * f * (3 - 2 * f)                      # smoothstep: vào/ra mềm ở mỗi bước
        px = self.x[s] + (self.x[s + 1] - self.x[s]) * e
        self._draw_state(px, start, nxt, prefix=f'iter {min(int(t), n)}/{n}    ')
        if redraw:
            self._redraw()

    # ---------- Điều khiển ----------
    def show_point(self, x0, eta):
        """Chỉ hiện chấm + tiếp tuyến + mũi tên tại x0 (chưa chạy)."""
        self._halt()
        self.x = []
        self.t = 0.0
        self.eta = eta
        self._preview = (x0, eta)
        self._set_title()
        self._draw_state(x0, x0, x0 - eta * grad(x0))
        self._redraw()
        self._notify()

    def set_eta_preview(self, eta):
        if not self.x and self._preview:
            self.show_point(self._preview[0], eta)

    def clear(self):
        self._halt()
        self.x = []
        self.t = 0.0
        self._preview = None
        self._hide_all()
        self._set_title()
        self.xlabel.set_text('Click hoặc kéo thả trên đồ thị để chọn điểm bắt đầu')
        self._redraw()
        self._notify()

    def load(self, x, eta, x0):
        """Nạp dãy điểm từ myGD1, đứng ở bước 0 (chưa chạy)."""
        self._halt()
        self.x = list(x)
        self.eta = eta
        self.t = 0.0
        self._preview = None
        self._set_title(x0, eta)
        self._render_t()
        self._notify()

    def resume(self):
        if not self.x or self.t >= self.n:
            return
        self.autoplay = True
        self.target = float(self.n)
        self._start_loop()
        self._notify()

    def pause(self):
        self._halt()
        self._notify()

    def step(self):
        """Chạy mượt tới bước nguyên kế tiếp rồi dừng."""
        if not self.x or self.t >= self.n:
            return
        self.autoplay = False
        self.target = min(float(self.n), np.floor(self.t + 1e-9) + 1)
        self._start_loop()
        self._notify()

    def stop(self):
        self._halt()

    def refresh(self):
        """Vẽ lại (vd. sau khi đổi kích thước cửa sổ, để tiếp tuyến đúng độ dài)."""
        if self.x:
            self._render_t()
        elif self._preview:
            x0, eta = self._preview
            self._draw_state(x0, x0, x0 - eta * grad(x0))
            self._redraw()

    # ---------- Vòng lặp thời gian ----------
    def _start_loop(self):
        self._cancel_job()
        self._last = time.perf_counter()
        if self._tk is not None:
            self._job = self._tk.after(15, self._tick)

    def _cancel_job(self):
        if self._job is not None and self._tk is not None:
            try:
                self._tk.after_cancel(self._job)
            except Exception:
                pass
        self._job = None

    def _halt(self):
        self.target = None
        self.autoplay = False
        self._cancel_job()

    def _tick(self):
        self._job = None
        if self.target is None:
            return
        now = time.perf_counter()
        dt_ms = min((now - self._last) * 1000, 100)   # chặn nhảy cóc khi máy bị khựng
        self._last = now
        self.t = min(self.t + dt_ms / max(self.interval, 1), self.target)
        self._render_t()
        if self.t >= self.target:
            finished = self.t >= self.n
            self.target = None
            self.autoplay = False
            self._notify()
            if finished and self.on_finish:
                self.on_finish()
        else:
            self._job = self._tk.after(15, self._tick)

    def _notify(self):
        if self.on_state:
            self.on_state()

    # ---------- Xuất GIF ----------
    def save_gif(self, path, progress=None):
        """Xuất animation (trượt mượt) ra GIF. Cần: pip install pillow."""
        if not self.x:
            raise ValueError('Chưa có dữ liệu, hãy bấm Start trước.')
        try:
            from PIL import Image
        except ImportError:
            raise RuntimeError('Cần cài Pillow: pip install pillow')
        adaptive = getattr(getattr(Image, 'Palette', Image), 'ADAPTIVE')

        self._halt()
        self._notify()
        old_t = self.t
        n = self.n
        sub = int(np.clip(round(self.interval / 40), 3, 8))   # số khung hình mỗi bước
        ts = [i / sub for i in range(n * sub + 1)]
        frames = []
        try:
            for k, t in enumerate(ts):
                self._render_t(t, redraw=False)
                buf = io.BytesIO()
                self.fig.savefig(buf, format='png', dpi=72, facecolor=self.fig.get_facecolor())
                buf.seek(0)
                img = Image.open(buf).convert('RGB').convert('P', palette=adaptive, colors=128)
                frames.append(img)
                if progress:
                    progress(k + 1, len(ts))
        finally:
            self.t = old_t
            self._render_t()

        durations = [40] * len(frames)
        durations[-1] = 1500                                   # dừng lại ở khung cuối
        frames[0].save(path, save_all=True, append_images=frames[1:],
                       duration=durations, loop=0)
