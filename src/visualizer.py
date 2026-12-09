import io
import time

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch

# ---------- Bảng màu (app.py dùng chung) ----------
BG = '#131720'        # nền cửa sổ / vùng vẽ (lớp tối sâu)
CARD = '#1B2130'      # panel, thẻ chứa đồ thị (lớp nhỉnh hơn)
BORDER = '#2A3346'    # viền mảnh
TEXT = '#E6E9F2'
MUTED = '#8B94A9'
TEAL = '#7EE0CF'      # đường cong
PINK = '#FF8FB1'      # chấm + mũi tên
LAVENDER = '#B79CFF'  # tiếp tuyến của thuật toán chính
AMBER = '#FFB86B'     # tiếp tuyến của thuật toán phụ (khi So sánh)
RED = '#FF6B6B'       # lỗi

DEFAULT_XMIN, DEFAULT_XMAX = -6.0, 6.0
TANGENT_HALF_PX = 70  # nửa chiều dài tiếp tuyến (tính theo pixel màn hình)
HINT = 'Click hoặc kéo thả trên đồ thị để chọn điểm bắt đầu'


class _Track:
    """Bộ hình vẽ cho một thuật toán: chấm, quầng sáng, tiếp tuyến, mũi tên bước kế."""

    def __init__(self, ax, tangent_color, dim):
        self.dim = dim                       # True: track phụ (chấm mờ hơn, nằm dưới)
        a = 0.45 if dim else 1.0
        dz = -0.5 if dim else 0.0
        self.name = ''
        self.xs = []
        self.status = 'converged'

        self.tangent, = ax.plot([], [], color=tangent_color, lw=2.2, solid_capstyle='round',
                                alpha=0.9 if dim else 1.0, zorder=3 + dz)
        self.drop, = ax.plot([], [], ':', color=MUTED, lw=1.1, alpha=a, zorder=3 + dz)
        self.ghost, = ax.plot([], [], 'o', ms=9, mfc='none', mec=PINK, mew=1.4,
                              alpha=0.8 * a, zorder=4 + dz)
        self.arrow = FancyArrowPatch((0, 0), (0, 0), arrowstyle='-|>', mutation_scale=16,
                                     color=PINK, lw=2, alpha=0.95 * a, zorder=4 + dz)
        self.arrow.set_visible(False)
        ax.add_patch(self.arrow)
        self.halo1, = ax.plot([], [], 'o', ms=26, color=PINK, alpha=0.12 * a, mew=0, zorder=5 + dz)
        self.halo2, = ax.plot([], [], 'o', ms=17, color=PINK, alpha=0.25 * a, mew=0, zorder=5 + dz)
        self.dot, = ax.plot([], [], 'o', ms=11 if dim else 9, mfc=PINK, mec='#FFE3EC', mew=1.2,
                            alpha=a, zorder=6 + dz)

    @property
    def n(self):
        return max(len(self.xs) - 1, 0)

    def set_run(self, run):
        if run is None:
            self.xs, self.name, self.status = [], '', 'converged'
        else:
            self.xs, self.name, self.status = list(run.xs), run.name, run.status

    def hide_step(self):
        self.arrow.set_visible(False)
        self.drop.set_data([], [])
        self.ghost.set_data([], [])

    def hide_all(self):
        self.hide_step()
        for a in (self.dot, self.halo1, self.halo2, self.tangent):
            a.set_data([], [])


class GDVisualizer:
    """Vẽ f(x): chấm trượt mượt dọc đường cong, kèm tiếp tuyến và mũi tên bước kế tiếp.

    Có hai "track": track chính (thuật toán đang chọn) và track phụ (chỉ hiện khi So sánh).
    Trạng thái chạy được điều khiển bằng: load / resume / pause / step / clear / show_point.
    Cần gọi attach(tk_widget) một lần để có vòng lặp thời gian (dùng after của Tk).
    """

    def __init__(self, func, xmin=DEFAULT_XMIN, xmax=DEFAULT_XMAX, interval=700):
        self.fig = Figure(figsize=(7, 5), dpi=100, facecolor=CARD)
        self.ax = self.fig.add_subplot(111)
        self.interval = interval        # ms cho mỗi bước
        self.on_state = None            # callback khi trạng thái chạy/dừng đổi
        self.on_finish = None           # callback khi chạy xong bước cuối

        self.func = func
        self.xmin, self.xmax = xmin, xmax
        self.t = 0.0                    # vị trí hiện tại, tính theo "số bước" (thực)
        self.eta = 0.1
        self.beta = None
        self.target = None              # t đích đang chạy tới (None = đang dừng)
        self.autoplay = False           # True: chạy liên tục; False: chạy 1 bước rồi dừng
        self._preview = None            # (x0, eta) khi chỉ hiện điểm chọn
        self._tk = None
        self._job = None
        self._last = 0.0

        self._build_axes()
        self.set_function(func, xmin, xmax)

    # ---------- Dựng khung tĩnh ----------
    def _build_axes(self):
        ax = self.ax
        self._set_bottom(1)
        ax.set_facecolor(BG)
        for sp in ax.spines.values():
            sp.set_color(BORDER)
        ax.tick_params(colors=MUTED, labelsize=9, length=3, color=BORDER)
        ax.grid(True, color=BORDER, alpha=0.6, linewidth=0.6)
        ax.set_axisbelow(True)

        # đường cong + quầng sáng nhẹ (dữ liệu được nạp trong set_function)
        self.curve = []
        for lw, a in ((9, 0.06), (5, 0.10)):
            ln, = ax.plot([], [], color=TEAL, lw=lw, alpha=a, solid_capstyle='round', zorder=2)
            self.curve.append(ln)
        ln, = ax.plot([], [], color=TEAL, lw=2.2, zorder=2)
        self.curve.append(ln)

        self.tracks = [_Track(ax, LAVENDER, dim=False), _Track(ax, AMBER, dim=True)]
        self.xlabel = ax.set_xlabel('', color=MUTED, fontsize=9.5, labelpad=8)

    def _set_bottom(self, lines):
        self.fig.subplots_adjust(left=0.085, right=0.965, top=0.90,
                                 bottom=0.14 if lines <= 1 else 0.20)

    def _set_title(self, x0=None, eta=None, beta=None):
        s = 'f(x) = ' + self.func.pretty
        if len(s) > 46:
            s = s[:43] + '…'
        if x0 is not None:
            s += f'   ·   x₀ = {x0:g}   ·   η = {eta:.2f}'
            if beta is not None:
                s += f'   ·   β = {beta:.2f}'
        self.ax.set_title(s, color=TEXT, fontsize=11, pad=10)

    def _update_curve(self):
        xs = np.linspace(self.xmin, self.xmax, 600)
        ys = np.asarray(self.func.f(xs), dtype=float)
        ok = np.isfinite(ys)
        for ln in self.curve:
            ln.set_data(xs, ys)
        if ok.any():
            lo, hi = np.percentile(ys[ok], [0.5, 99.5])
            if hi - lo < 1e-9:
                lo, hi = lo - 1, hi + 1
            pad = 0.10 * (hi - lo)
            lo, hi = lo - pad, hi + pad
        else:
            lo, hi = -1.0, 1.0
        self.ax.set_xlim(self.xmin, self.xmax)
        self.ax.set_ylim(lo, hi)

    # ---------- Kết nối vòng lặp thời gian ----------
    def attach(self, tk_widget):
        self._tk = tk_widget

    @property
    def has_run(self):
        return bool(self.tracks[0].xs)

    @property
    def n(self):
        return max((tr.n for tr in self.tracks if tr.xs), default=0)

    @property
    def finished(self):
        return self.has_run and self.t >= self.n

    @property
    def is_playing(self):
        return self.autoplay and self.target is not None

    # ---------- Vẽ ----------
    def _redraw(self):
        self.fig.canvas.draw_idle()

    def _tangent_ends(self, x, y, m):
        """Hai đầu tiếp tuyến, độ dài cố định theo pixel dù độ dốc thế nào."""
        (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
        bb = self.ax.bbox
        px_x = bb.width / (x1 - x0)
        px_y = bb.height / (y1 - y0)
        vx, vy = px_x, m * px_y
        length = np.hypot(vx, vy)
        ux, uy = vx / length, vy / length
        dx = ux * TANGENT_HALF_PX / px_x
        dy = uy * TANGENT_HALF_PX / px_y
        return [x - dx, x + dx], [y - dy, y + dy]

    def _hide_all(self):
        for tr in self.tracks:
            tr.hide_all()

    def _draw_track(self, tr, px, start=None, nxt=None):
        """Vẽ một track tại vị trí px; trả về (cost, grad) tại px."""
        f, df = self.func.f, self.func.df
        py, m = float(f(px)), float(df(px))
        for a in (tr.dot, tr.halo1, tr.halo2):
            a.set_data([px], [py])
        if np.isfinite(py) and np.isfinite(m):
            tr.tangent.set_data(*self._tangent_ends(px, py, m))
        else:
            tr.tangent.set_data([], [])

        if start is not None and nxt is not None and abs(nxt - start) > 1e-4:
            sy, ny = float(f(start)), float(f(nxt))
            tr.arrow.set_positions((start, sy), (nxt, sy))
            tr.arrow.set_visible(True)
            tr.drop.set_data([nxt, nxt], [sy, ny])
            tr.ghost.set_data([nxt], [ny])
        else:
            tr.hide_step()
        return py, m

    @staticmethod
    def _position(tr, t):
        """Vị trí của track tại thời điểm t (đã làm mượt từng bước)."""
        n = tr.n
        if n == 0:
            return tr.xs[0], None, None, 0
        if t >= n:
            s, f = n - 1, 1.0
            start = nxt = None                       # đã dừng: không còn bước kế
        else:
            s = int(t)
            f = t - s
            start, nxt = tr.xs[s], tr.xs[s + 1]
        e = f * f * (3 - 2 * f)                      # smoothstep: vào/ra mềm ở mỗi bước
        px = tr.xs[s] + (tr.xs[s + 1] - tr.xs[s]) * e
        return px, start, nxt, min(int(t), n)

    def _render_t(self, t=None, redraw=True):
        t = self.t if t is None else t
        active = [tr for tr in self.tracks if tr.xs]
        lines = []
        for tr in active:
            px, start, nxt, it = self._position(tr, t)
            py, m = self._draw_track(tr, px, start, nxt)
            text = f'iter {it}/{tr.n}    x = {px:.3f}    cost = {py:.3f}    grad = {m:.4f}'
            if len(active) > 1:
                text = f'{tr.name}:  ' + text
            if t >= tr.n and tr.status == 'diverged':
                text += '    · phân kỳ'
            lines.append(text)
        for tr in self.tracks:
            if not tr.xs:
                tr.hide_all()
        self._set_bottom(len(lines))
        self.xlabel.set_text('\n'.join(lines))
        if redraw:
            self._redraw()

    # ---------- Điều khiển ----------
    def set_function(self, func, xmin, xmax):
        """Đổi hàm và/hoặc miền x: dừng mọi thứ, vẽ lại đường cong và trục."""
        self._halt()
        self.func = func
        self.xmin, self.xmax = float(xmin), float(xmax)
        for tr in self.tracks:
            tr.set_run(None)
        self.t = 0.0
        self._preview = None
        self._update_curve()
        self._hide_all()
        self._set_title()
        self._set_bottom(1)
        self.xlabel.set_text(HINT)
        self._redraw()
        self._notify()

    def show_point(self, x0, eta):
        """Chỉ hiện chấm + tiếp tuyến + mũi tên tại x0 (chưa chạy)."""
        self._halt()
        for tr in self.tracks:
            tr.set_run(None)
        self.t = 0.0
        self.eta = eta
        self._preview = (x0, eta)
        self._set_title()
        self._hide_all()
        self._set_bottom(1)
        self._draw_preview(x0, eta)
        self._redraw()
        self._notify()

    def _draw_preview(self, x0, eta):
        tr = self.tracks[0]
        py, m = self._draw_track(tr, x0, x0, x0 - eta * float(self.func.df(x0)))
        self.xlabel.set_text(f'x = {x0:.3f}    cost = {py:.3f}    grad = {m:.4f}')

    def set_eta_preview(self, eta):
        if not self.has_run and self._preview:
            self.show_point(self._preview[0], eta)

    def clear(self):
        self._halt()
        for tr in self.tracks:
            tr.set_run(None)
        self.t = 0.0
        self._preview = None
        self._hide_all()
        self._set_title()
        self._set_bottom(1)
        self.xlabel.set_text(HINT)
        self._redraw()
        self._notify()

    def load(self, primary, secondary, eta, beta, x0):
        """Nạp kết quả chạy (Run) cho track chính và track phụ (có thể None), đứng ở bước 0."""
        self._halt()
        self.tracks[0].set_run(primary)
        self.tracks[1].set_run(secondary)
        self.eta, self.beta = eta, beta
        self.t = 0.0
        self._preview = None
        self._hide_all()
        self._set_title(x0, eta, beta)
        self._render_t()
        self._notify()

    def resume(self):
        if not self.has_run or self.t >= self.n:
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
        if not self.has_run or self.t >= self.n:
            return
        self.autoplay = False
        self.target = min(float(self.n), np.floor(self.t + 1e-9) + 1)
        self._start_loop()
        self._notify()

    def stop(self):
        self._halt()

    def refresh(self):
        """Vẽ lại (vd. sau khi đổi kích thước cửa sổ, để tiếp tuyến đúng độ dài)."""
        if self.has_run:
            self._render_t()
        elif self._preview:
            self._draw_preview(*self._preview)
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
        """Xuất animation (trượt mượt, cả hai chấm nếu đang So sánh) ra GIF. Cần: pip install pillow."""
        if not self.has_run:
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
