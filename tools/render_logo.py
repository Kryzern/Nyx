"""Renders docs/logo.png: the bar orb from slipstream-hud/src/hud.hlsl (glass + particle ring), in numpy.
Usage: python tools/render_logo.py docs/logo.png 2048 7.7  (path, size, time)"""
import numpy as np, sys
from PIL import Image
S = int(sys.argv[2]); T = float(sys.argv[3]); out = sys.argv[1]
pos = lambda x, y: np.power(np.maximum(0.0, x), y)
gauss = lambda x: np.exp(-x * x)
R = S * 0.40; half = R / 0.826; c = S / 2
unit = half * 0.826 / 54.0; DOT = 1.0
yy, xx = np.mgrid[0:S, 0:S].astype(np.float64) + 0.5
p = np.stack([(xx - c) / half, (yy - c) / half], -1)
def grain(px):
    v = np.stack([px[..., 0], px[..., 1], px[..., 0]], -1) * 0.1031; v = v - np.floor(v)
    v = v + (v * v[..., [1, 2, 0]]).sum(-1, keepdims=True) + 33.33
    v = v - np.floor(v)  # frac after dot add? HLSL: v += dot(...); then frac((v.x+v.y)*v.z)
    r = (v[..., 0] + v[..., 1]) * v[..., 2]; return r - np.floor(r) - 0.5
t = T; n = grain(np.floor(np.stack([xx, yy], -1) / (S / 1400)))
tint = np.array([0.694, 0.8, 1.0])
xy = p / 0.826; r = np.linalg.norm(xy, axis=-1)
z = np.sqrt(np.maximum(0, 1 - r * r)); d = xy / np.maximum(r, 1e-3)[..., None]
th = -0.44; a = d[..., 0] * np.cos(th) + d[..., 1] * np.sin(th); b = d[..., 0] * np.sin(th) - d[..., 1] * np.cos(th)
soft = pos(-a * .76 + b * .65, 5); pin = pos(-a * .6 + b * .8, 85); light = pos(a * .7 - b * .714, 22)
split = pos(a * .62 - b * .785, 10) + .53 * pos(-a * .7 - b * .714, 25)
edge = gauss((r - .904) / .068); rim = gauss((r - .97) / .036)
refr = gauss((1 - z - .37 - .088 * b) / .049) * (soft * .2 + light * .16)
rainbow = np.stack([gauss((r - .941) / .033), gauss((r - .904) / .03), gauss((r - .875) / .037)], -1)
refl = (rim * (.24 + .43 * soft + .66 * light) + edge * (.6 * pin + .18 * soft + .26 * pos(a * .9 + b * .436, 9)) + refr)[..., None] * np.array([.91, .97, 1.1]) + rainbow * split[..., None]
pitch = .64 * np.sin(t * .61); tilt = .38 * np.cos(t * .88)
X = xy[..., 0] * np.cos(pitch) + z * np.sin(pitch)
Y = xy[..., 1] * np.cos(tilt) + (z * np.cos(pitch) - xy[..., 0] * np.sin(pitch)) * np.sin(tilt)
wave = .4 * np.sin(3.7 * X + t) + .32 * np.cos(3.1 * Y - t * .76) + .15 * np.sin(6 * z - t * .9)
arc = Y + .56 * X + .13 * np.sin(6 * X + t * .5) + wave * .65
strand = 1 / (1 + pos(np.abs(arc + .26 * np.sin(5 * arc + t)) * 19, 2)); film = 1 / (1 + arc * arc * 25)
fire = 1 / (1 + pos(np.abs(xy[..., 1] - .46 + .5 * xy[..., 0] + .13 * np.cos(t + 4 * z)) * 9, 2))
key = pos(xy[..., 0] * -.48 + xy[..., 1] * -.85 + .12 * z, 6)
col = (.028 + n * .072 + .06 * (1 - z) + .4 * strand * film + .37 * fire ** 3)[..., None] \
    + tint * (((strand * .46 + film * .25 + fire * .18 + .04) * (.6 + .4 * z) + key * .86 + rim * .39)[..., None]) + refl * .56
# particles, form 0
q = xy * 54.0; acc = np.zeros(q.shape[:2] + (4,))
for i in range(180):
    band = i % 4; ang = i * 2.399963 + t * 1.4
    rad = 31 + 4 * np.sin(ang * 3 - t * 2) + band * 2
    px_ = rad * np.cos(ang); py_ = rad * np.sin(ang) * (.88 + .11 * np.cos(2 * t + band * .9)) + 4 * np.cos(ang + t + band)
    pz = np.sin(ang * 2 - 6 * t + band * .84)
    uv = (q - np.array([px_, py_])) / ((3.5 + .65 * pz) * 1.45); l = np.linalg.norm(uv, axis=-1)
    size_px = (3.5 + .65 * pz) * 1.45 * unit * DOT
    uv = (q - np.array([px_, py_])) / ((3.5 + .65 * pz) * 1.45 * DOT); l = np.linalg.norm(uv, axis=-1)
    aa = 1.5 / size_px
    core = 1 - np.clip((l - (.66 - aa)) / (2 * aa + .12), 0, 1)
    halo = .3 * np.exp(-((l / .95) ** 2) * 2.0)
    al = np.clip(core + halo * (1 - core), 0, 1) * (.53 + .46 * pz)
    s = np.clip((pz - .1) / .7, 0, 1); s = s * s * (3 - 2 * s)
    pc = tint * (1 - s) + s
    acc = np.concatenate([pc * al[..., None], al[..., None]], -1) + acc * (1 - al[..., None])
inside = (r < 1)[..., None]
c2 = col * .62; c2 = acc[..., :3] * 1.15 + c2 * (1 - acc[..., 3:4]); c2 = c2 + refl * .28
col = np.where(inside, c2, col)
feather = 1.8 / (half * 2) * (S / 160)
e0, e1 = 1 - feather, 1 + feather; k = np.clip((r - e0) / (e1 - e0), 0, 1); mask = 1 - k * k * (3 - 2 * k)
rgb = tint * (1 - mask[..., None]) + col * mask[..., None]
alpha = np.maximum(mask, .18 * np.exp(-np.abs(r - 1) * 22))
img = np.concatenate([np.clip(rgb, 0, 1), alpha[..., None]], -1)
Image.fromarray((img * 255 + .5).astype(np.uint8), "RGBA").save(out)
