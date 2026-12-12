"""Realistic t-shirt mockups: text print with displacement + multiply/normal blending."""
import sys, os, json
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

S = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(S, 'out')
os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.join(OUT, 'closeups'), exist_ok=True)

LINE1 = 'fumar uns baseados e comer umas coisinhas.'
LINE2 = ['fumar uns baseados', 'e comer umas coisinhas.']

WORK = 4000   # internal working width (px)
FINAL = 2000  # deliverable width
K = WORK / 1536

# Base photo geometry, measured on the 1536 px originals.
# ppc: pixels per cm from 52 cm chest (torso width). hps: high point shoulder y. neck: front neckline (bottom of band) y.
BASES = {
    'front_light': dict(ppc=665/52, cx=772, hps=155, neck=310),
    'front_dark':  dict(ppc=810/52, cx=774, hps=150, neck=300),
    'back_light':  dict(ppc=660/52, cx=773, neck=205),
    'back_dark':   dict(ppc=688/52, cx=778, neck=225),
}

FONTS = {
    'F1': (os.path.join(S, 'fonts/InstrumentSerif-Italic.ttf'), None, 'Instrument Serif itálico'),
    'F2': (os.path.join(S, 'fonts/Inter%5Bopsz,wght%5D.ttf'), 'Regular', 'Inter regular'),
    'F3': (os.path.join(S, 'fonts/IBMPlexMono-Regular.ttf'), None, 'IBM Plex Mono regular'),
}

COLORS = {  # shirt, ink, light/dark base
    'C1': ('#F2EFE8', '#1F4D3A', 'light', 'off-white / verde-garrafa'),
    'C2': ('#F2EFE8', '#B5532F', 'light', 'off-white / terracota'),
    'C3': ('#FAFAF8', '#111111', 'light', 'branco / preto'),
    'C4': ('#1A1A1A', '#EDE3CC', 'dark',  'preto / creme'),
    'C5': ('#1E2A44', '#F2EFE8', 'light', 'azul-marinho / off-white'),
    'C6': ('#D9CBB0', '#4A3426', 'light', 'areia / marrom-café'),
}

# Position: side, lines, width cm, placement
POS = {
    'P1': dict(side='front', lines=2, w=8,  ref='hps',  top=18, dx=10.0, align='left',   label='peito esq.'),
    'P2': dict(side='front', lines=2, w=11, ref='hps',  top=18, dx=10.0, align='left',   label='peito esq.'),
    'P3': dict(side='front', lines=2, w=20, ref='neck', top=8,  dx=0,    align='center', label='centro do peito'),
    'P4': dict(side='front', lines=1, w=26, ref='neck', top=9,  dx=0,    align='center', label='centro do peito'),
    'P5': dict(side='front', lines=1, w=18, ref='neck', top=3,  dx=0,    align='center', label='abaixo da gola'),
    'P6': dict(side='back',  lines=1, w=16, ref='neck', top=5,  dx=0,    align='center', label='costas, nuca'),
}

def hex2rgb(h):
    h = h.lstrip('#'); return np.array([int(h[i:i+2], 16) for i in (0, 2, 4)], np.float32) / 255.

def srgb2lin(c): return np.where(c <= 0.04045, c/12.92, ((c+0.055)/1.055)**2.4)
def lin2srgb(c):
    c = np.clip(c, 0, 1); return np.where(c <= 0.0031308, c*12.92, 1.055*c**(1/2.4)-0.055)

_cache = {}
def load_base(name):
    if name in _cache: return _cache[name]
    im = Image.open(os.path.join(S, 'base', name + '.png')).convert('RGB')
    h = round(im.height * K)
    im = im.resize((WORK, h), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32) / 255.
    g = cv2.cvtColor((a*255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)/255.
    # shirt mask: deviation from a per-row linear background estimate
    bl = g[:, 10:30].mean(1, keepdims=True); br = g[:, -30:-10].mean(1, keepdims=True)
    t = np.linspace(0, 1, g.shape[1])[None]
    bg = bl*(1-t) + br*t
    if 'dark' in name:
        m = (g < 0.40).astype(np.uint8)
    else:
        # background = neutral gray close to the row's bg level, connected to the image border
        ab = cv2.GaussianBlur(a, (0, 0), 4); gbl = cv2.GaussianBlur(g, (0, 0), 4)
        chroma = ab[..., 0] - ab[..., 2]
        bglike = ((np.abs(gbl - bg) < 0.05) & (chroma < 0.035)).astype(np.uint8)
        bglike = cv2.morphologyEx(bglike, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        ff = bglike.copy(); h_, w_ = ff.shape
        msk = np.zeros((h_+2, w_+2), np.uint8)
        for sx, sy in [(5, 5), (w_-6, 5), (5, h_-6), (w_-6, h_-6), (w_//2, h_-6), (5, h_//2), (w_-6, h_//2)]:
            if ff[sy, sx]: cv2.floodFill(ff, msk, (sx, sy), 2)
        m = (ff != 2).astype(np.uint8)
        if 'back' in name:   # drop the dress-form neck above the collar
            m[:round(BASES[name]['neck']*K - 22*K)] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]); m = (lab == big).astype(np.float32)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 6.0); m = np.clip((m-0.5)*3+0.5, 0, 1)
    _cache[name] = (a, g, m)
    return _cache[name]

def recolor(a, g, m, target_hex):
    """Recolor the shirt keeping its luminance structure (folds, shading)."""
    tgt = srgb2lin(hex2rgb(target_hex))
    lin = srgb2lin(a); L = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    ref = np.median(L[m > 0.9])
    shade = L / max(ref, 1e-4)
    shade = np.clip(shade, 0.0, 1.6)
    # for very light targets, compress highlights so whites don't clip
    new = tgt[None, None] * shade[..., None]
    new = np.where(new > 0.9, 0.9 + (new-0.9)*0.3, new)
    out = lin*(1-m[..., None]) + new*m[..., None]
    return lin2srgb(out).astype(np.float32), shade

def render_text(font_key, lines, width_px, align):
    path, var, _ = FONTS[font_key]
    probe = 400
    f = ImageFont.truetype(path, probe)
    if var: f.set_variation_by_name(var)
    w = max(f.getlength(l) for l in lines)
    size = probe * width_px / w
    f = ImageFont.truetype(path, max(4, round(size)))
    if var: f.set_variation_by_name(var)
    asc, desc = f.getmetrics()
    lh = round(size * 1.18)
    W = int(max(f.getlength(l) for l in lines)) + 40
    H = lh*(len(lines)-1) + asc + desc + 40
    im = Image.new('L', (W, H), 0); d = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        lw = f.getlength(l)
        x = 20 if align == 'left' else 20 + (W-40-lw)/2
        d.text((x, 20 + i*lh), l, font=f, fill=255)
    arr = np.asarray(im).astype(np.float32)/255.
    ys, xs = np.where(arr > 0.02)
    arr = arr[ys.min():ys.max()+1, xs.min():xs.max()+1]   # tight ink bbox
    return arr

def place(base_name, pos, font_key):
    a, g, m = load_base(base_name); b = BASES[base_name]; p = POS[pos]
    ppc = b['ppc'] * K
    lines = LINE2 if p['lines'] == 2 else [LINE1]
    txt = render_text(font_key, lines, p['w']*ppc, p['align'])
    th, tw = txt.shape
    refy = (b['hps'] if p['ref'] == 'hps' else b['neck']) * K
    top = round(refy + p['top']*ppc)
    cx = b['cx']*K + p['dx']*ppc   # +dx = viewer's right = wearer's left
    left = round(cx - tw/2)
    layer = np.zeros(g.shape, np.float32)
    layer[top:top+th, left:left+tw] = txt
    return layer, (left, top, tw, th), ppc

_fields = {}
def disp_field(g, key, strength):
    """Offset field from fabric luminance (folds), computed on the full image."""
    if key in _fields: return _fields[key]
    gb = cv2.GaussianBlur(g, (0, 0), 9)
    gx = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=5); gy = cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=5)
    lo = gb - cv2.GaussianBlur(gb, (0, 0), 60)
    gx /= (np.abs(gx).max() + 1e-6); gy /= (np.abs(gy).max() + 1e-6); lo /= (np.abs(lo).max() + 1e-6)
    _fields[key] = (strength*(0.6*lo + 0.8*gx), strength*(0.6*lo + 0.8*gy))
    return _fields[key]

def displace(layer, dx, dy):
    h, w = layer.shape
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(layer, X + dx, Y + dy, cv2.INTER_LINEAR, borderValue=0)

def compose(shirt, shade, g, m, layer, ink_hex, dark, z=1, rng=None):
    ink = srgb2lin(hex2rgb(ink_hex))
    lin = srgb2lin(shirt)
    # fabric micro-texture from the photo (high-pass of luminance)
    hp = g - cv2.GaussianBlur(g, (0, 0), 3*z)
    if z > 1:   # upsampled photo has no fine weave: add jersey-like grain under the ink
        rng = rng or np.random.default_rng(1)
        n = rng.normal(0, 1, g.shape).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), 0.8*z/2)
        hp = hp + 0.012*n/n.std()
    alpha = cv2.GaussianBlur(layer, (0, 0), 0.7) * m
    if not dark:
        # multiply
        alpha = np.clip(alpha*(0.96 + 1.2*hp), 0, 1)
        mult = 1 - alpha[..., None]*(1 - ink[None, None])
        out = lin * mult
    else:
        # normal ~92% opacity, then inherit fabric shading
        sh = np.clip(cv2.GaussianBlur(shade, (0, 0), 1.5), 0.45, 1.35)
        inkpx = ink[None, None] * sh[..., None] * (1 + 2.5*hp[..., None])
        a2 = np.clip(alpha*0.92*(1 + 1.5*hp), 0, 1)[..., None]
        out = lin*(1-a2) + inkpx*a2
    return lin2srgb(out)

def to_img(arr): return Image.fromarray((np.clip(arr, 0, 1)*255+0.5).astype(np.uint8))

def make(pos, color, font):
    shirt_hex, ink_hex, tone, _ = COLORS[color]
    side = POS[pos]['side']
    base_name = f'{side}_{"dark" if tone == "dark" else "light"}'
    a, g, m = load_base(base_name)
    shirt, shade = recolor(a, g, m, shirt_hex)
    layer, bbox, ppc = place(base_name, pos, font)
    dx, dy = disp_field(g, base_name, 7*K)
    layer = displace(layer, dx, dy)
    dark_ink = color in ('C4', 'C5')
    out = compose(shirt, shade, g, m, layer, ink_hex, dark_ink)
    big = to_img(out)
    name = f'{pos}_{color}_{font}'
    big.resize((FINAL, round(big.height*FINAL/WORK)), Image.LANCZOS).save(os.path.join(OUT, name + '.png'), optimize=True)
    if pos in ('P1', 'P2', 'P6'):
        Z = 3
        l, t, w, h = bbox
        mw, mh = int(w*0.35 + 5*ppc), int(h*0.9 + 4*ppc)
        x0, y0 = max(0, l-mw), max(0, t-mh); x1, y1 = min(WORK, l+w+mw), min(a.shape[0], t+h+mh)
        up = lambda arr: cv2.resize(arr[y0:y1, x0:x1], ((x1-x0)*Z, (y1-y0)*Z), interpolation=cv2.INTER_CUBIC)
        ac, gc, mc = np.clip(up(a), 0, 1), np.clip(up(g), 0, 1), np.clip(up(m), 0, 1)
        shc, shadec = recolor(ac, gc, mc, shirt_hex)
        p = POS[pos]; lines = LINE2 if p['lines'] == 2 else [LINE1]
        txt = render_text(font, lines, p['w']*ppc*Z, p['align'])
        lay = np.zeros(gc.shape, np.float32)
        ty, tx = (t-y0)*Z, (l-x0)*Z + (w*Z - txt.shape[1])//2
        lay[ty:ty+txt.shape[0], tx:tx+txt.shape[1]] = txt
        lay = displace(lay, up(dx)*Z, up(dy)*Z)
        oc = compose(shc, shadec, gc, mc, lay, ink_hex, dark_ink, z=Z)
        ci = to_img(oc)
        ci.resize((1600, round(ci.height*1600/ci.width)), Image.LANCZOS).save(os.path.join(OUT, 'closeups', name + '_close.png'), optimize=True)
    return name

if __name__ == '__main__':
    jobs = json.loads(sys.argv[2])
    for pos, color, font in jobs:
        print(make(pos, color, font), flush=True)
