"""
Анимированный цветок из цветных символов (по картинке flower.jpg).

Установка:  pip install pygame numpy pillow
Запуск:     python flower_anim.py [путь_к_картинке]

Анимация: растёт стебель -> цветок раскрывается -> лепестки колышутся,
тычинки пульсируют светом, символы мерцают.
Клавиши: R - заново, Пробел - пауза, Esc - выход.
"""
import math
import os
import sys

import numpy as np
from PIL import Image

# ------------------------------ настройки --------------------------------
CELL_W, CELL_H = 6, 8          # размер клетки с символом, px
WIN_H = 900                    # высота окна; ширина считается по картинке
FPS = 30
CHARS = " .'`,:;-~+=*ilItfLCG08%#@"   # от тёмного к яркому
STEM_TIME = 2.2                # сек: рост стебля
BLOOM_TIME = 3.5               # сек: раскрытие цветка
HEAD_PIVOT = (0.535, 0.375)    # где цветок крепится к стеблю (доли картинки)
SPLIT = 0.56                   # ниже этой линии (доли высоты) - только стебель
DARK_CUTOFF = 0.06             # темнее этого - не рисуем символ


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def load_source(path, cols, rows):
    im = Image.open(path).convert("RGB")
    # храним в 2x разрешении сетки для плавной выборки
    im = im.resize((cols * 2, rows * 2), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def bilinear(src, u, v):
    """Билинейная выборка src (H,W,3) по координатам в долях [0..1]."""
    H, W, _ = src.shape
    x = np.clip(u * (W - 1), 0, W - 1.001)
    y = np.clip(v * (H - 1), 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    a = src[y0, x0] * (1 - fx) + src[y0, x0 + 1] * fx
    b = src[y0 + 1, x0] * (1 - fx) + src[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy


def frame(src, t, cols, rows, rng):
    """Возвращает (индексы символов, цвета) размера (rows, cols)."""
    aspect = cols * CELL_W / (rows * CELL_H)       # = 1 т.к. сетка подогнана
    gx, gy = np.meshgrid((np.arange(cols) + 0.5) / cols, (np.arange(rows) + 0.5) / rows)
    px, py = HEAD_PIVOT

    # --- рост стебля снизу вверх, затем раскрытие цветка ---
    stem_p = smooth(t / STEM_TIME)
    bloom_p = smooth((t - STEM_TIME * 0.7) / BLOOM_TIME)
    # лёгкий "перелёт" в конце раскрытия
    k = bloom_p + 0.035 * math.sin(bloom_p * math.pi) * (1 if bloom_p < 1 else 0)
    k = max(k, 1e-3)

    u, v = gx.copy(), gy.copy()

    # голова цветка: всё, что выше точки крепления
    head_w = smooth((SPLIT + 0.06 - gy) / 0.06)    # 1 в цветке, 0 в стебле
    # масштабирование от точки крепления (бутон -> цветок)
    u = px + (u - px) / (1 + (k - 1) * head_w)
    v = py + (v - py) / (1 + (k - 1) * head_w)

    # --- колыхание ---
    ang = np.arctan2(gy - py, gx - px)
    rad = np.hypot(gx - px, (gy - py))
    # лепестки "дышат" и трепещут по углу
    flutter = 0.012 * np.sin(3 * ang + t * 1.6) + 0.008 * np.sin(5 * ang - t * 2.3)
    breathe = 1 + 0.018 * math.sin(t * 1.1)
    amp = head_w * bloom_p
    u = px + (u - px) * (breathe + flutter * amp)
    v = py + (v - py) * (breathe + flutter * amp)
    # весь цветок покачивается на стебле: чем выше, тем сильнее
    height = np.clip((1 - gy) , 0, 1)
    sway = 0.012 * math.sin(t * 0.9) * (height ** 2.2) * bloom_p
    u = u + sway + 0.004 * np.sin(t * 1.7 + gy * 6) * head_w * bloom_p
    v = v + 0.004 * np.sin(t * 1.3 + gx * 5) * head_w * bloom_p

    rgb = bilinear(src, u, v)

    # --- маски появления ---
    stem_mask = (gy >= 1 - stem_p * (1 - SPLIT + 0.04)).astype(np.float32)  # стебель растёт вверх
    head_mask = smooth((bloom_p * 1.4) - 0.1 * rad / 0.5)                  # цветок проявляется от центра
    mask = np.where(gy > SPLIT + 0.03, stem_mask, head_mask * (stem_p > 0.9))
    rgb = rgb * mask[..., None]

    # --- свечение тычинок: тёплые оранжевые пиксели пульсируют ---
    warm = np.clip((rgb[..., 0] - rgb[..., 2]) * 2.0, 0, 1)
    pulse = 1 + 0.25 * math.sin(t * 2.4) * warm
    rgb = np.clip(rgb * pulse[..., None] * (1 + 0.08 * math.sin(t * 0.8)), 0, 1)

    # --- яркость -> символ (+ мерцание) ---
    lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    flicker = (rng.random(lum.shape) - 0.5) * 0.06
    idx = np.clip((lum + flicker * (lum > 0.1)) * (len(CHARS) - 1) * 1.15, 0, len(CHARS) - 1).astype(int)
    idx[lum < DARK_CUTOFF] = 0

    # цвет символа чуть ярче исходного, чтобы буквы читались на чёрном
    col = np.clip(rgb ** 0.65 * 1.35, 0, 1)
    return idx, (col * 255).astype(np.uint8)


def main():
    import pygame

    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "flower.jpg")
    img = Image.open(path)
    iw, ih = img.size

    rows = WIN_H // CELL_H
    cols = int(round(rows * CELL_H * (iw / ih) / CELL_W))
    src = load_source(path, cols, rows)

    pygame.init()
    screen = pygame.display.set_mode((cols * CELL_W, rows * CELL_H))
    pygame.display.set_caption("flower")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas,couriernew,dejavusansmono,monospace", CELL_H + 1, bold=True)
    cache = {}

    def glyph(i, c):
        key = (i, c[0] >> 3, c[1] >> 3, c[2] >> 3)
        g = cache.get(key)
        if g is None:
            g = font.render(CHARS[i], True, ((key[1] << 3) | 4, (key[2] << 3) | 4, (key[3] << 3) | 4))
            cache[key] = g
        return g

    rng = np.random.default_rng(1)
    t, paused, running = 0.0, False, True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                t = 0.0
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                paused = not paused
        if not paused:
            t += 1 / FPS

        idx, col = frame(src, t, cols, rows, rng)
        screen.fill((0, 0, 0))
        rr, cc = np.nonzero(idx > 0)
        screen.blits(
            [(glyph(int(idx[r, c]), col[r, c]), (int(c) * CELL_W, int(r) * CELL_H)) for r, c in zip(rr, cc)],
            doreturn=False,
        )
        pygame.display.flip()
        clock.tick(FPS)
    pygame.quit()


if __name__ == "__main__":
    main()