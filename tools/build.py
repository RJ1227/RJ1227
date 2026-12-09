"""Photo -> hex-character portrait with relightable normals.
Outputs: data.json (for the hover page) and portrait.svg (animated light for README)."""
import json, numpy as np, cv2
from scipy.ndimage import distance_transform_edt, gaussian_filter

COLS, CW, CH = 116, 6.0, 10.0
CROP = (110, 40, 690, 800)  # x0, y0, x1, y1
ROWS = round(COLS * (CROP[3]-CROP[1]) / (CROP[2]-CROP[0]) * CW / CH)
FRAMES, STEP = 24, 0.25
LEVELS = 9
HEX = "0123456789ABCDEF"

x0, y0, x1, y1 = CROP
rgba = cv2.imread("cut.png", cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1]
photo = cv2.imread("photo.jpg")[y0:y1, x0:x1]
H, W = photo.shape[:2]
alpha = rgba[..., 3].astype(np.float32) / 255
lum = cv2.createCLAHE(2.5, (8, 8)).apply(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 255

# --- height field: inflated silhouette + head ellipsoid + luminance detail
mask = (alpha > 0.5).astype(np.float32)
height = np.sqrt(distance_transform_edt(mask)) * 6
fx, fy, fw, fh = 265 - x0, 140 - y0, 250, 330   # face box in the 800px photo
faces = [1]
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
cx, cy, rx, ry = fx + fw / 2, fy + fh * 0.45, fw * 0.62, fh * 0.85
e = 1 - ((xx - cx) / rx) ** 2 - ((yy - cy) / ry) ** 2
height += np.sqrt(np.clip(e, 0, 1)) * fw * 0.45
nose = np.exp(-(((xx - cx) / (fw * 0.09)) ** 2 + ((yy - (fy + fh * 0.55)) / (fh * 0.16)) ** 2))
height += nose * fw * 0.07
height += gaussian_filter(lum, 2) * 12 * mask
height = gaussian_filter(height * mask, 4)

# --- sample to character grid
def grid(a, interp=cv2.INTER_AREA):
    return cv2.resize(a, (COLS, ROWS), interpolation=interp)

g_h = grid(height) * (COLS / W)          # height in grid-cell units (x)
g_m = grid(alpha)
g_l = grid(lum)
gy, gx = np.gradient(g_h)
gy = gy * (CW / CH)                       # cells are taller than wide
n = np.dstack([-gx, -gy, np.ones_like(gx)])
n /= np.linalg.norm(n, axis=2, keepdims=True)
albedo = np.clip((g_l - g_l[g_m > .5].min()) / (np.ptp(g_l[g_m > .5]) + 1e-6), 0, 1) ** 0.8
chars = [[HEX[min(15, int(albedo[r, c] * 16))] for c in range(COLS)] for r in range(ROWS)]
face_c = ((cx / W) * COLS, (cy / H) * ROWS)

def shade(lx, ly, lz=34.0, soft=0.0):
    """light at grid position (lx, ly), height lz; soft>0 fades shadows (bigger light)"""
    d = np.dstack([lx - np.arange(COLS)[None, :] + 0 * g_h, (ly - np.arange(ROWS)[:, None]) * (CH / CW) + 0 * g_h, lz - g_h])
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    diff = np.clip(((n * d).sum(2) + 0.3) / 1.3, 0, 1)  # wrapped diffuse
    # self-shadow: march toward the light over the height field
    sh = np.ones_like(diff)
    for t in np.linspace(2, 24, 16):
        px = np.clip(np.arange(COLS)[None, :] + d[..., 0] * t, 0, COLS - 1).astype(int)
        py = np.clip(np.arange(ROWS)[:, None] + d[..., 1] * t * (CW / CH), 0, ROWS - 1).astype(int)
        hit = g_h[py, px] > g_h + d[..., 2] * t + 0.4
        sh = np.where(hit, sh * 0.5, sh)
    sh = sh + (1 - sh) * soft
    v = 0.07 + 0.93 * albedo * (0.08 + 0.92 * diff * sh) ** 0.9
    return np.where(g_m > .5, v, 0)

if __name__ == "__main__":
    json.dump({"cols": COLS, "rows": ROWS, "cw": CW, "ch": CH, "face": face_c,
               "chars": ["".join(r) for r in chars],
               "albedo": np.round(albedo * (g_m > .5), 3).flatten().tolist(),
               "h": np.round(g_h, 2).flatten().tolist(),
               "n": np.round(n, 3).reshape(-1, 3).tolist()},
              open("data.json", "w"), separators=(",", ":"))

    PW, PH = COLS * CW, ROWS * CH
    PAD_T, PAD_B = 16, 40
    grays = [f"#{int(28 + (255 - 28) * (i / (LEVELS - 1)) ** 1.1):02x}" * 1 for i in range(LEVELS)]
    grays = [f"#{g[1:]*3}" for g in grays]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" xml:space="preserve" viewBox="0 0 {PW:.0f} {PH + PAD_T + PAD_B:.0f}" width="{PW:.0f}">',
           '<style>text{font-family:Consolas,Menlo,"DejaVu Sans Mono",monospace;font-size:10px;white-space:pre}</style>',
           f'<rect width="100%" height="100%" rx="10" fill="#0d1117"/>',
           f'<g transform="translate(0 {PAD_T})">']
    # dim background digits, static
    rng = np.random.default_rng(7)
    for r in range(ROWS):
        row = "".join(HEX[rng.integers(16)] if g_m[r, c] <= .5 else " " for c in range(COLS))
        out.append(f'<text x="0" y="{(r + 1) * CH - 2:.0f}" fill="#161b22" textLength="{PW:.0f}">{row}</text>')
    # timeline: full flood light (held), narrow into the orbit, orbit, widen back
    fcx, fcy = face_c[0], face_c[1] - 4
    orbit = []
    for f in range(FRAMES):
        a = 2 * np.pi * f / FRAMES
        orbit.append((fcx + np.cos(a + np.pi) * 40, fcy - 12 + np.sin(a + np.pi) * 12, 34.0, 0.0, STEP))
    sx0, sy0 = orbit[0][:2]
    mid = lambda t: (fcx + (sx0 - fcx) * t, fcy + (sy0 - fcy) * t, 140 - 106 * t, 0.85 - 0.85 * t, STEP)
    frames = [(fcx, fcy, 140.0, 0.85, 1.8), mid(0.35), mid(0.7)] + orbit + [mid(0.7), mid(0.35)]
    T = sum(f[4] for f in frames)
    t0 = 0.0
    for k, (lx, ly, lz, soft, dur) in enumerate(frames):
        v = shade(lx, ly, lz, soft)
        q = np.clip((v * (LEVELS - 1) + 0.5).astype(int), 0, LEVELS - 1)
        s0, s1 = t0 / T, (t0 + dur) / T
        t0 += dur
        if k == 0:
            anim = f'values="1;0" keyTimes="0;{s1:.4f}"'
        elif k == len(frames) - 1:
            anim = f'values="0;1" keyTimes="0;{s0:.4f}"'
        else:
            anim = f'values="0;1;0" keyTimes="0;{s0:.4f};{s1:.4f}"'
        out.append(f'<g opacity="{1 if k == 0 else 0}"><animate attributeName="opacity" {anim} '
                   f'dur="{T:.2f}s" calcMode="discrete" repeatCount="indefinite"/>')
        for lev in range(1, LEVELS):
            for r in range(ROWS):
                row = "".join(chars[r][c] if q[r, c] == lev else " " for c in range(COLS))
                if row.strip():
                    out.append(f'<text x="0" y="{(r + 1) * CH - 2:.0f}" fill="{grays[lev]}" textLength="{PW:.0f}">{row}</text>')
        px, py, rad = lx * CW, ly * CH, 14 + (lz - 34) * 0.6
        out.append(f'<circle cx="{px:.0f}" cy="{py:.0f}" r="{rad:.0f}" fill="#ffd27a" opacity="{0.18 if lz < 60 else 0.08}"/>'
                   f'<circle cx="{px:.0f}" cy="{py:.0f}" r="4" fill="#ffe7b3"/></g>')
    out.append('</g>')
    out.append(f'<text x="{PW / 2:.0f}" y="{PH + PAD_T + 26:.0f}" text-anchor="middle" fill="#6e7681" '
               f'style="font-size:12px">ALBEDO IN HEX · NORMALS ESTIMATED · LIGHT MOVES, SHADOWS FOLLOW</text>')
    out.append('</svg>')
    open("portrait.svg", "w").write("\n".join(out))
    print("faces", len(faces), "svg KB", round(len("\n".join(out)) / 1024))
