from __future__ import annotations

import logging
import math
import os
import threading
import time
from bisect import bisect_right
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from ibot.face.anim import Anim, FaceAnimator, nod_offset
from ibot.face.model import FaceModel, FaceState
from ibot.messages import Phase

log = logging.getLogger(__name__)

WIDTH, HEIGHT = 800, 480
FPS = 30
EDGE = 24
PANEL_TOP = 40
PANEL_BOTTOM = HEIGHT - EDGE
SUBTITLE_TOP = 400
SUBTITLE_BOTTOM = HEIGHT - 14
SUBTITLE_WIDTH = 660
CAPTION_SIZES = (17, 16, 15)
IDLE_PANEL_X = 424
REPORT_PANEL_X = 308
SUPERSAMPLE = 2
DISPLAY_FONT = Path(__file__).with_name("fonts") / "BlexMonoNerdFont-Medium.ttf"

BG_TOP = (18, 23, 36)
BG_BOTTOM = (6, 8, 14)
BG_GLOW = (40, 60, 90)
EYE_TOP = (200, 214, 232)
EYE_BOTTOM = (255, 255, 255)
EYE_EDGE = (150, 186, 214)
GLOW = (70, 180, 235)
BROW = (128, 182, 212)
MOUTH = (140, 208, 238)
MOUTH_IN = (8, 16, 28)
IRIS_TOP = (40, 104, 178)
IRIS_BOTTOM = (104, 186, 240)
IRIS_EDGE = (24, 56, 104)
PUPIL = (14, 20, 34)
CATCHLIGHT = (255, 255, 255)
MOUTH_SHADE = (34, 70, 96)
TEXT = (232, 238, 244)
MUTED = (140, 152, 170)
ACCENT = (96, 196, 236)
LISTEN = (112, 206, 150)
PANEL = (18, 24, 38)
PANEL_EDGE = (44, 56, 80)
SHADOW = (0, 0, 0)
PILL = (20, 34, 50)
PILL_EDGE = (62, 110, 140)
BULB = (255, 210, 96)

PERSON_FRESH_S = 0.6

KEYS = {
    "space": "start",
    "return": "start",
    "r": "repeat",
    "s": "skip",
    "p": "pause",
    "e": "end",
    "x": "reset",
    "escape": "quit",
    "q": "quit",
}


def _mix(a, b, t: float):
    t = max(0.0, min(1.0, t))
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b, strict=True))


def _qr_matrix(data: str) -> list[list[bool]]:
    import segno

    qr = segno.make(data, error="m", micro=False)
    return [[bool(cell) for cell in row] for row in qr.matrix]


class FaceWindow:
    def __init__(self, model: FaceModel, *, fullscreen: bool) -> None:
        self._model = model
        self._fullscreen = fullscreen
        self._animator = FaceAnimator()
        self._face = (WIDTH / 2, HEIGHT / 2, 1.0)
        self._window = None
        self._k = 1.0
        self._offset = (0, 0)

    def open(self) -> None:
        import pygame
        import pygame.gfxdraw

        if self._fullscreen and os.uname().sysname == "Linux" and not os.environ.get("DISPLAY"):
            os.environ.setdefault("SDL_VIDEODRIVER", "kmsdrm")
        pygame.display.init()
        pygame.font.init()
        self._pg = pygame
        self._gfx = pygame.gfxdraw
        if self._fullscreen:
            self._display = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            pygame.display.set_caption("HR-D2")
            pygame.mouse.set_visible(False)
        else:
            self._window = pygame.Window(
                "HR-D2", (WIDTH, HEIGHT), allow_high_dpi=True, resizable=True
            )
        self._layout()

    def _layout(self) -> None:
        pg = self._pg
        if self._window is not None:
            self._display = self._window.get_surface()
        dw, dh = self._display.get_size()
        self._k = min(dw / WIDTH, dh / HEIGHT)
        size = (round(WIDTH * self._k), round(HEIGHT * self._k))
        self._offset = ((dw - size[0]) // 2, (dh - size[1]) // 2)
        self._screen = pg.Surface(size, 0, 32, (0xFF0000, 0xFF00, 0xFF, 0))
        self._opaque = self._display.get_masks()[3] != 0
        self._fonts: dict[int, pg.font.Font] = {}
        self._qr_cache: dict[tuple[str, int], pg.Surface] = {}
        self._text_cache: dict[tuple, pg.Surface] = {}
        self._sprites: dict[tuple, pg.Surface] = {}
        self._background = self._make_background()
        log.info("face %sx%s px, scale %.2f", dw, dh, self._k)

    def run(self, on_key: Callable[[str], None], stop: threading.Event) -> None:
        self.open()
        pygame = self._pg
        clock = pygame.time.Clock()
        last = time.monotonic()
        try:
            while not stop.is_set():
                now = time.monotonic()
                for event in pygame.event.get():
                    self._event(event, on_key, now)
                dt, last = min(0.1, now - last), now
                state = self._model.snapshot()
                if now - state.person_at < PERSON_FRESH_S:
                    self._animator.look_at(state.head_x - state.person_x, 0.3 * state.person_y, now)
                self.draw(state, now, dt)
                self._present()
                if self._window is not None:
                    self._window.flip()
                else:
                    pygame.display.flip()
                clock.tick(FPS)
        finally:
            pygame.quit()

    def _present(self) -> None:
        if self._offset != (0, 0):
            self._display.fill((0, 0, 0))
        self._display.blit(self._screen, self._offset)
        if self._opaque:
            self._display.fill((0, 0, 0, 255), special_flags=self._pg.BLEND_RGBA_MAX)

    def _logical(self, x: float, y: float) -> tuple[float, float]:
        if self._window is not None:
            ww, wh = self._window.size
            dw, dh = self._display.get_size()
            x, y = x * dw / max(1, ww), y * dh / max(1, wh)
        return (x - self._offset[0]) / self._k, (y - self._offset[1]) / self._k

    def _event(self, event, on_key: Callable[[str], None], now: float) -> None:
        pg = self._pg
        if event.type in (pg.QUIT, pg.WINDOWCLOSE):
            on_key("quit")
        elif event.type == pg.WINDOWSIZECHANGED and self._window is not None:
            self._layout()
        elif event.type == pg.KEYDOWN:
            name = KEYS.get(pg.key.name(event.key))
            if name:
                on_key(name)
        elif event.type == pg.MOUSEMOTION:
            x, y = self._logical(*event.pos)
            cx, cy, scale = self._face
            self._animator.look_at((x - cx) / (320 * scale), (y - cy) / (220 * scale), now)
        elif event.type in (pg.MOUSEBUTTONDOWN, pg.FINGERDOWN):
            if event.type == pg.FINGERDOWN:
                dw, dh = self._display.get_size()
                x = (event.x * dw - self._offset[0]) / self._k
                y = (event.y * dh - self._offset[1]) / self._k
            else:
                x, y = self._logical(*event.pos)
            cx, cy, scale = self._face
            if math.hypot(x - cx, (y - cy) * 1.3) < 300 * scale:
                self._animator.poke(now)

    def draw(self, state: FaceState, now: float, dt: float) -> None:
        self._screen.blit(self._background, (0, 0))
        anim = self._animator.step(state, self._model.level(), now, dt)
        if state.phase is Phase.IDLE:
            self._draw_face(anim, state, now, (0, 24, IDLE_PANEL_X, HEIGHT - 24), 0.78)
            self._draw_idle(state)
        elif state.phase is Phase.DONE and state.report is not None:
            self._draw_face(anim, state, now, (0, 24, REPORT_PANEL_X, HEIGHT - 24), 0.56)
            self._draw_report(state)
        else:
            self._draw_face(anim, state, now, (0, 24, WIDTH, SUBTITLE_TOP - 24), 1.0)
            self._draw_captions(state, now)
        if state.mac_brain:
            self._brain_pill()

    def _brain_pill(self) -> None:
        bulb, label = chr(0xF06E8), "Intelligent"
        bulb_w = self._font(15).size(bulb)[0] / self._k
        text_w = self._font(13).size(label)[0] / self._k
        h, pad, gap = 26, 11, 6
        w = pad + bulb_w + gap + text_w + pad
        x, y = WIDTH - EDGE - w, 8
        self._panel((x, y, w, h), h / 2, PILL, PILL_EDGE, 1.5)
        self._text(bulb, 15, BULB, (x + pad, y + h / 2), anchor="midleft")
        self._text(label, 13, TEXT, (x + pad + bulb_w + gap, y + h / 2), anchor="midleft")

    def _make_background(self):
        pg = self._pg
        w, h = self._screen.get_size()
        surface = pg.Surface((w, h))
        for y in range(h):
            surface.fill(_mix(BG_TOP, BG_BOTTOM, y / h), (0, y, w, 1))
        glow = pg.Surface((w, h), pg.SRCALPHA)
        for i in range(24):
            t = i / 24
            rect = pg.Rect(0, 0, w * (1.2 - t * 0.8), h * (1.1 - t * 0.75))
            rect.center = (w // 2, int(h * 0.42))
            pg.draw.ellipse(glow, (*BG_GLOW, int(3 + 15 * t * t)), rect)
        surface.blit(glow, (0, 0))
        return surface

    def _font(self, size: int):
        px = max(6, round(size * self._k))
        font = self._fonts.get(px)
        if font is None:
            font = self._pg.font.Font(DISPLAY_FONT, px)
            self._fonts[px] = font
        return font

    def _line_h(self, size: int) -> float:
        return self._font(size).get_height() / self._k

    def _text(self, text: str, size: int, color, pos, anchor: str = "topleft") -> float:
        key = (text, size, color)
        surface = self._text_cache.get(key)
        if surface is None:
            surface = self._font(size).render(text, True, color)
            if len(self._text_cache) > 256:
                self._text_cache.clear()
            self._text_cache[key] = surface
        k = self._k
        rect = surface.get_rect(**{anchor: (round(pos[0] * k), round(pos[1] * k))})
        self._screen.blit(surface, rect)
        return rect.height / k

    def _wrapped(
        self,
        text: str,
        size: int,
        color,
        x: float,
        y: float,
        width: float,
        max_lines: int,
    ) -> float:
        font = self._font(size)
        px_width = round(width * self._k)
        lines = _wrap(font, text, px_width)
        if len(lines) > max_lines:
            lines = [*lines[: max_lines - 1], _ellipsize(font, lines[max_lines - 1], px_width)]
        for line in lines:
            self._text(line, size, color, (x, y))
            y += self._line_h(size) + 4
        return y

    def _aapoly(self, points, color, surface=None) -> None:
        if len(points) < 3:
            return
        surface = self._screen if surface is None else surface
        pts = [(round(x), round(y)) for x, y in points]
        self._gfx.aapolygon(surface, pts, color)
        self._gfx.filled_polygon(surface, pts, color)

    def _dot(self, x: float, y: float, r: float, color) -> None:
        cx, cy, rr = round(x), round(y), max(1, round(r))
        self._gfx.aacircle(self._screen, cx, cy, rr, color)
        self._gfx.filled_circle(self._screen, cx, cy, rr, color)

    def _stroke(self, points, width: float, color, closed: bool = False) -> None:
        if len(points) < 2:
            return
        k = self._k
        hw = max(1.0, width * k / 2)
        pts = [(x * k, y * k) for x, y in points]
        n = len(pts)
        left, right = [], []
        for i, (x, y) in enumerate(pts):
            if closed:
                ax, ay = pts[(i - 1) % n]
                bx, by = pts[(i + 1) % n]
            else:
                ax, ay = pts[max(0, i - 1)]
                bx, by = pts[min(n - 1, i + 1)]
            dx, dy = bx - ax, by - ay
            length = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / length * hw, dx / length * hw
            left.append((x + nx, y + ny))
            right.append((x - nx, y - ny))
        if closed:
            for i in range(n):
                j = (i + 1) % n
                self._aapoly([left[i], left[j], right[j], right[i]], color)
            return
        self._aapoly(left + right[::-1], color)
        for x, y in (pts[0], pts[-1]):
            self._dot(x, y, hw, color)

    def _smooth_blit(self, surf, center) -> None:
        pg = self._pg
        w, h = surf.get_size()
        small = pg.transform.smoothscale(
            surf.premul_alpha(), (max(1, round(w / SUPERSAMPLE)), max(1, round(h / SUPERSAMPLE)))
        )
        rect = small.get_rect(center=(round(center[0]), round(center[1])))
        self._screen.blit(small, rect, special_flags=pg.BLEND_PREMULTIPLIED)

    def _radial(self, w: int, h: int, color, peak: int):
        key = ("radial", w, h, color, peak)
        sprite = self._sprites.get(key)
        if sprite is None:
            pg = self._pg
            sprite = pg.Surface((w, h), pg.SRCALPHA)
            steps = 32
            for i in range(steps):
                t = i / steps
                rect = pg.Rect(0, 0, max(1, w * (1 - t)), max(1, h * (1 - t)))
                rect.center = (w // 2, h // 2)
                pg.draw.ellipse(sprite, (*color, int(peak / 2 * (t + 1 / steps) ** 1.4)), rect)
            self._sprites[key] = sprite
        return sprite

    def _iris(self, r: int):
        key = ("iris", r)
        sprite = self._sprites.get(key)
        if sprite is None:
            pg = self._pg
            sprite = pg.Surface((2 * r + 2, 2 * r + 2), pg.SRCALPHA)
            c = r + 1
            for y in range(-r, r + 1):
                half = math.sqrt(max(0.0, r * r - y * y))
                color = (*_mix(IRIS_TOP, IRIS_BOTTOM, (y + r) / (2 * r)), 255)
                pg.draw.line(sprite, color, (c - half, c + y), (c + half, c + y))
            pg.draw.circle(sprite, (*IRIS_EDGE, 255), (c, c), r, max(2, round(r * 0.07)))
            self._sprites[key] = sprite
        return sprite

    def _gradient(self, w: int, h: int, top: int, span: int):
        key = ("eye", w, h, top, span)
        sprite = self._sprites.get(key)
        if sprite is None:
            pg = self._pg
            sprite = pg.Surface((w, h), pg.SRCALPHA)
            for y in range(h):
                color = _mix(EYE_TOP, EYE_BOTTOM, (y - top) / max(1, span))
                sprite.fill((*color, 255), (0, y, w, 1))
            self._sprites[key] = sprite
        return sprite

    def _work(self, name: str, w: int, h: int):
        key = (name, w, h)
        surface = self._sprites.get(key)
        if surface is None:
            surface = self._pg.Surface((w, h), self._pg.SRCALPHA)
            self._sprites[key] = surface
        surface.fill((0, 0, 0, 0))
        return surface

    def _panel(self, rect, radius: float, fill, edge, edge_w: float):
        k = self._k
        w, h = round(rect[2] * k), round(rect[3] * k)
        key = ("panel", w, h, radius, fill, edge, edge_w)
        sprite = self._sprites.get(key)
        if sprite is None:
            pg = self._pg
            ss = SUPERSAMPLE * 2
            big = pg.Surface((w * ss, h * ss), pg.SRCALPHA)
            r = round(radius * k * ss)
            pg.draw.rect(big, (*edge, 255), big.get_rect(), border_radius=r)
            inset = max(1, round(edge_w * k * ss))
            pg.draw.rect(
                big,
                (*fill, 255),
                big.get_rect().inflate(-2 * inset, -2 * inset),
                border_radius=max(0, r - inset),
            )
            sprite = pg.transform.smoothscale(big.premul_alpha(), (w, h))
            self._sprites[key] = sprite
        self._screen.blit(
            sprite,
            (round(rect[0] * k), round(rect[1] * k)),
            special_flags=self._pg.BLEND_PREMULTIPLIED,
        )

    def _draw_face(self, a: Anim, state: FaceState, now: float, area, scale: float) -> None:
        x0, y0, w, h = area
        k = self._k
        p = a.pose
        cx = x0 + w / 2 + a.head_x * scale
        cy = y0 + h / 2 - 36 * scale + (a.head_y + nod_offset(now - state.nod_at)) * scale
        self._face = (cx, cy, scale)
        eye_w, eye_h = 112 * scale, 150 * scale
        spread = 140 * scale
        blink = self._animator.blink(now)
        gx, gy = a.gaze_x * 10 * scale, a.gaze_y * 7 * scale
        for side in (-1, 1):
            ex = cx + side * spread + gx
            ey = cy - side * p["tilt"] * 10 * scale + gy
            glow = self._radial(round(eye_w * 1.9 * k), round(eye_h * 1.6 * k), GLOW, 48)
            glow.set_alpha(round(80 * p["glow"]))
            self._screen.blit(glow, glow.get_rect(center=(round(ex * k), round(ey * k))))
            self._eye(a, ex, ey, eye_w, eye_h, side, blink, scale)
            brow = p["brow_l"] if side < 0 else p["brow_r"]
            self._brow(ex, ey, eye_w, eye_h, side, brow, p["lid"], p["glow"], scale)
        self._mouth(a, cx + gx * 0.3, cy + 150 * scale, scale)
        if state.expression == "thinking" and state.phase not in (Phase.IDLE, Phase.PAUSED):
            for i in range(3):
                phase = (now * 2.0 - i * 0.3) % 2.0
                r = (4 + 3 * max(0.0, math.sin(phase * math.pi))) * scale
                pos = (cx + 255 * scale + i * 20 * scale, cy - 115 * scale)
                self._dot(pos[0] * k, pos[1] * k, r * k, ACCENT)

    def _eye(self, a: Anim, ex, ey, ew, eh, side: int, blink: float, scale: float) -> None:
        p = a.pose
        half_w = ew / 2
        base_h = eh / 2
        half_h = base_h * (1 + 0.06 * max(0.0, min(0.12, p["open"] - 1.0)) / 0.12)
        squint = 1 - 0.3 * max(0.0, p["skew"] * side)
        close = 1.0 - max(0.0, min(1.0, p["open"] * squint)) * blink
        n = 48
        tops: list[tuple[float, float]] = []
        bots: list[tuple[float, float]] = []
        for i in range(n + 1):
            u = -1 + 2 * i / n
            u = math.copysign(abs(u) ** 0.85, u)
            x = u * half_w
            edge = half_h * (1 - abs(u) ** 2.6) ** (1 / 2.6)
            lid = -half_h * 1.05 + close * 2.1 * half_h + p["lid"] * u * (-side) * 0.35 * half_h
            low = half_h * 1.05 - p["smile"] * 1.9 * half_h * (1 - 0.5 * u * u)
            top, bot = max(-edge, lid), min(edge, low)
            if bot - top > 0.5:
                tops.append((x, top))
                bots.append((x, bot))
        tallest = max((b[1] - t[1] for t, b in zip(tops, bots, strict=True)), default=0.0)
        color = _mix(BG_BOTTOM, EYE_EDGE, p["glow"])
        if tallest < 0.08 * half_h:
            y = ey + half_h * 0.55
            self._stroke([(ex - half_w * 0.8, y), (ex + half_w * 0.8, y)], 6 * scale, color)
            return
        pg = self._pg
        s = self._k * SUPERSAMPLE
        sw, sh = math.ceil(ew * s) + 8, math.ceil(eh * 1.12 * s) + 8
        ox, oy = sw / 2, sh / 2
        surf = self._work("eye", sw, sh)
        surf.blit(self._gradient(sw, sh, round(oy - base_h * s), round(2 * base_h * s)), (0, 0))
        r = 0.7 * half_w
        ix = ox + a.gaze_x * (half_w - r - 5 * scale) * s
        iy = oy + (0.08 * base_h + a.gaze_y * (base_h - r) * 0.55) * s
        iris = self._iris(round(r * s))
        surf.blit(iris, iris.get_rect(center=(round(ix), round(iy))))
        pg.draw.circle(surf, (*PUPIL, 255), (ix, iy), 1.1 * p["pupil"] * r * s)
        rs = r * s
        for dx, dy, size in ((-0.3, -0.32, 0.22), (0.3, 0.32, 0.09)):
            pg.draw.circle(surf, (*CATCHLIGHT, 255), (ix + dx * rs, iy + dy * rs), size * rs)
        mask = self._work("mask", sw, sh)
        outline = [(ox + x * s, oy + y * s) for x, y in tops + bots[::-1]]
        alpha = round(255 * max(0.0, min(1.0, p["glow"])))
        pg.draw.polygon(mask, (255, 255, 255, alpha), outline)
        surf.blit(mask, (0, 0), special_flags=pg.BLEND_RGBA_MULT)
        pg.draw.polygon(surf, (*color, 255), outline, max(2, round(1.6 * s)))
        self._smooth_blit(surf, (ex * self._k, ey * self._k))

    def _brow(self, ex, ey, ew, eh, side: int, raise_: float, lid: float, glow: float, scale):
        y = ey - eh / 2 - 26 * scale - raise_ * 28 * scale
        outer = (ex + side * ew * 0.4, y)
        inner = (ex - side * ew * 0.4, y + lid * 36 * scale)
        pts = []
        for i in range(9):
            t = i / 8
            bow = 3 * scale * math.sin(t * math.pi)
            pts.append(
                (outer[0] + (inner[0] - outer[0]) * t, outer[1] + (inner[1] - outer[1]) * t - bow)
            )
        self._stroke(pts, 8 * scale, _mix(BG_BOTTOM, BROW, 0.4 + 0.6 * glow))

    def _mouth(self, a: Anim, cx: float, cy: float, scale: float) -> None:
        p = a.pose
        o = max(0.0, min(1.0, a.mouth_open))
        half = 66 * scale * (1 - 0.2 * o) * (1 - 0.35 * p["squeeze"])
        cx += p["skew"] * 10 * scale
        lip = _mix(BG_BOTTOM, MOUTH, 0.35 + 0.65 * p["glow"])
        n = 32
        upper, lower = [], []
        for i in range(n + 1):
            t = -1 + 2 * i / n
            env = 1 - t * t
            base = cy + p["curve"] * 20 * scale * env - p["skew"] * 8 * scale * t
            round_ = max(0.0, 1 - t * t) ** 0.6
            upper.append((cx + t * half, base - o * 5 * scale * round_))
            lower.append((cx + t * half, base + o * 30 * scale * round_))
        if o < 0.04:
            self._stroke(upper, 5 * scale, lip)
            return
        k = self._k
        lw = 2.5 * scale
        outer = [(x * k, (y - lw) * k) for x, y in upper]
        outer += [(x * k, (y + lw) * k) for x, y in lower[::-1]]
        self._aapoly(outer, lip)
        for x, y in (upper[0], upper[-1]):
            self._dot(x * k, y * k, lw * k, lip)
        gap = [i for i in range(n + 1) if lower[i][1] - upper[i][1] > 2 * lw + 1.0 / k]
        if len(gap) < 3:
            return
        top = [(upper[i][0], upper[i][1] + lw) for i in gap]
        bottom = [(lower[i][0], lower[i][1] - lw) for i in gap]
        self._aapoly([(x * k, y * k) for x, y in top + bottom[::-1]], MOUTH_IN)
        mid = gap[len(gap) // 4 : len(gap) - len(gap) // 4]
        if len(mid) >= 3:
            depth = {i: lower[i][1] - lw - (lower[i][1] - upper[i][1] - 2 * lw) * 0.4 for i in mid}
            tongue = [(lower[i][0], depth[i]) for i in mid]
            tongue += [(lower[i][0], lower[i][1] - lw) for i in mid[::-1]]
            self._aapoly(
                [(x * k, y * k) for x, y in tongue],
                _mix(MOUTH_IN, MOUTH_SHADE, min(1.0, o * 1.6)),
            )

    def _draw_captions(self, state: FaceState, now: float) -> None:
        label = {
            Phase.PREPARING: "Preparing your interview…",
            Phase.PAUSED: "Paused",
            Phase.CLOSING: "Preparing your feedback…",
        }.get(state.phase)
        if state.listening:
            text = "Listening…"
            cy = SUBTITLE_BOTTOM - self._line_h(16) / 2
            total = 36 + 10 + self._font(16).size(text)[0] / self._k
            x0 = WIDTH / 2 - total / 2
            for i in range(5):
                h = 4 + 10 * abs(math.sin(now * 4.0 + i * 0.9))
                bx = x0 + 2 + i * 8
                self._stroke([(bx, cy - h / 2), (bx, cy + h / 2)], 3, LISTEN)
            self._text(text, 16, MUTED, (x0 + 46, cy), anchor="midleft")
            return
        lines: list[str] = []
        size = CAPTION_SIZES[0]
        if state.robot_caption:
            room = SUBTITLE_BOTTOM - SUBTITLE_TOP - (self._line_h(15) + 6 if label else 0)
            size, lines = caption_page(
                self._font,
                self._line_h,
                state.robot_caption,
                SUBTITLE_WIDTH * self._k,
                room,
                math.inf if state.caption_done else (now - state.caption_at) * state.speech_cps,
            )
        line_h = self._line_h(size) + 4
        y = SUBTITLE_BOTTOM - len(lines) * line_h + 4
        if label:
            self._subtitle(label, 15, ACCENT, y - self._line_h(15) - 6)
        for line in lines:
            self._subtitle(line, size, TEXT, y)
            y += line_h

    def _subtitle(self, text: str, size: int, color, y: float) -> None:
        self._text(text, size, SHADOW, (WIDTH / 2 + 1.5, y + 1.5), anchor="midtop")
        self._text(text, size, color, (WIDTH / 2, y), anchor="midtop")

    def _draw_idle(self, state: FaceState) -> None:
        x, width = self._side_panel(IDLE_PANEL_X)
        self._text("HR-D2", 32, TEXT, (x, 56))
        self._text("Interview practice", 17, MUTED, (x, 101))
        y, size = 134, 136
        label_width = width - size - 16
        font = self._font(16)
        for label, data in state.links[:2]:
            qr = self._qr(data, size)
            qr_rect = qr.get_rect(
                center=(round((x + size / 2) * self._k), round((y + size / 2) * self._k))
            )
            self._screen.blit(qr, qr_rect)
            if data.startswith(("http://", "https://")) and label.endswith(data):
                address = data
                if font.size(address)[0] > round(label_width * self._k):
                    address = address.replace("://", "://\n", 1)
                label = f"{label.removesuffix(data).rstrip()}\n{address}"
            self._wrapped(label, 16, TEXT, x + size + 16, y + 8, label_width, 4)
            y += size + 4
        self._text("Start from your phone", 17, ACCENT, (x, PANEL_BOTTOM - 12), anchor="bottomleft")

    def _draw_report(self, state: FaceState) -> None:
        report = state.report
        assert report is not None
        x, width = self._side_panel(REPORT_PANEL_X)
        y = self._wrapped(report.headline, 21, TEXT, x, PANEL_TOP + 16, width, 3) + 12
        footer_top = PANEL_BOTTOM - 48
        heading_h = self._line_h(18) + 8
        line_h = self._line_h(16) + 4
        strengths = report.coaching_strengths or report.strengths
        improvements = report.coaching_improvements or report.improvements
        groups = [
            (title, items, color)
            for title, items, color in (
                ("What went well", strengths, LISTEN),
                ("What to work on", improvements, ACCENT),
            )
            if items
        ]
        for i, (title, items, color) in enumerate(groups):
            remaining = len(groups) - i
            group_end = y + (footer_top - y - 12 * (remaining - 1)) / remaining
            self._text(title, 18, color, (x, y))
            y += heading_h
            for item in items[:2]:
                lines = min(3, int((group_end - y - 4) // line_h))
                if lines < 1:
                    break
                self._text("•", 16, color, (x, y))
                y = self._wrapped(item, 16, TEXT, x + 18, y, width - 18, lines) + 4
            y += 12
        self._text(
            "Full report and a new interview on your phone",
            15,
            MUTED,
            (x, PANEL_BOTTOM - 14),
            anchor="bottomleft",
        )

    def _side_panel(self, x: int) -> tuple[int, int]:
        width = WIDTH - EDGE - x
        self._panel((x, PANEL_TOP, width, PANEL_BOTTOM - PANEL_TOP), 16, PANEL, PANEL_EDGE, 2)
        return x + 20, width - 40

    def _qr(self, data: str, size: int):
        px = round(size * self._k)
        key = (data, px)
        surface = self._qr_cache.get(key)
        if surface is None:
            pg = self._pg
            matrix = _qr_matrix(data)
            border = 4
            n = len(matrix) + 2 * border
            cell = max(1, px // n)
            surface = pg.Surface((cell * n, cell * n))
            surface.fill((255, 255, 255))
            for r, row in enumerate(matrix):
                for c, dark in enumerate(row):
                    if dark:
                        surface.fill(
                            (0, 0, 0), ((c + border) * cell, (r + border) * cell, cell, cell)
                        )
            self._qr_cache[key] = surface
        return surface


def _wrap(font, text: str, width: int) -> list[str]:
    return [
        line
        for paragraph in text.splitlines()
        for line in _wrap_cached(font, " ".join(paragraph.split()), width)
    ]


def caption_page(font_for, line_h, text: str, px_width: float, height: float, spoken: float):
    size = CAPTION_SIZES[-1]
    for size in CAPTION_SIZES:
        lines = _wrap(font_for(size), text, round(px_width))
        fit = max(1, int((height + 4) // (line_h(size) + 4)))
        if len(lines) <= fit:
            return size, lines
    pages = [lines[i : i + fit] for i in range(0, len(lines), fit)]
    start = 0
    for index, page in enumerate(pages):
        chars = sum(len(line) + 1 for line in page)
        if spoken < start + chars or index == len(pages) - 1:
            break
        start += chars
    if index < len(pages) - 1:
        page = [*page[:-1], page[-1] + " …"]
    return size, page


def _ellipsize(font, text: str, width: int) -> str:
    while text:
        if font.size(text + "…")[0] <= width:
            return text + "…"
        text = text[:-1]
    return "…"


@lru_cache(maxsize=256)
def _wrap_cached(font, text: str, width: int) -> tuple[str, ...]:
    lines: list[str] = []
    line = ""
    for word in text.split(" "):
        candidate = f"{line} {word}".strip()
        if font.size(candidate)[0] <= width:
            line = candidate
            continue
        if line:
            lines.append(line)
        while word and font.size(word)[0] > width:
            fitting = bisect_right(
                range(1, len(word) + 1), width, key=lambda n: font.size(word[:n])[0]
            )
            end = max(1, fitting)
            lines.append(word[:end])
            word = word[end:]
        line = word
    if line:
        lines.append(line)
    return tuple(lines)
