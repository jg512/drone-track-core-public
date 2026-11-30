"""Overview diagram, version 2: adds zones / events and the operator in the loop (decision fed back as evidence,
logged decisions as retraining labels). Writes docs/assets/architecture_v2.svg; version 1 stays untouched.

    python scripts/diagrams/architecture_v2.py
"""
from pathlib import Path

F = "font-family='-apple-system,Segoe UI,Helvetica,Arial,sans-serif'"
C = {'gray': ('#F1EFE8', '#5F5E5A', '#444441', '#5F5E5A'), 'teal': ('#E1F5EE', '#0F6E56', '#085041', '#0F6E56'),
     'purple': ('#EEEDFE', '#534AB7', '#3C3489', '#534AB7'), 'coral': ('#FAECE7', '#993C1D', '#712B13', '#993C1D'),
     'amber': ('#FAEEDA', '#BA7517', '#633806', '#854F0B')}


def box(x, y, w, h, ramp, t1, t2, dash=False):
    f, s, t, st = C[ramp]; d = " stroke-dasharray='4 3'" if dash else ''
    return (f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='8' fill='{f}' stroke='{s}' stroke-width='1'{d}/>"
            f"<text x='{x + w / 2}' y='{y + 20}' text-anchor='middle' dominant-baseline='central' font-size='14' font-weight='600' fill='{t}' {F}>{t1}</text>"
            f"<text x='{x + w / 2}' y='{y + 39}' text-anchor='middle' dominant-baseline='central' font-size='12' fill='{st}' {F}>{t2}</text>")


def line(x1, y1, x2, y2, dash=False, col='#73726c'):
    d = " stroke-dasharray='4 3'" if dash else ''
    return f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{col}' stroke-width='1.3' marker-end='url(#a)'{d}/>"


def path(d, dash=False, col='#73726c', m='a'):
    dd = " stroke-dasharray='4 3'" if dash else ''
    return f"<path d='{d}' fill='none' stroke='{col}' stroke-width='1.3' marker-end='url(#{m})'{dd}/>"


def text(x, y, s, size=12, col='#5F5E5A', anchor='start', weight='400'):
    return f"<text x='{x}' y='{y}' text-anchor='{anchor}' font-size='{size}' font-weight='{weight}' fill='{col}' {F}>{s}</text>"


def group(x, y, w, h, label, lx=16):
    return (f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='12' fill='none' stroke='#B4B2A9' stroke-dasharray='4 4'/>"
            + text(x + lx, y + 18, label))


W, H = 680, 560
o = []
# per camera
o.append(group(30, 16, 620, 114, 'Every camera, every frame'))
o.append(box(50, 50, 170, 56, 'gray', 'Cameras', '1 to 4 cheap cameras'))
o.append(box(255, 50, 170, 56, 'teal', 'Motion × contrast', 'Finds small movers'))
o.append(box(460, 50, 170, 56, 'teal', 'Tiny CNN', 'Keeps drone-like spots'))
o += [line(222, 78, 252, 78), line(427, 78, 457, 78)]
o.append(path('M545 108 L545 152 L115 152 L115 206'))
# per object
o.append(group(30, 176, 620, 114, 'Every tracked object'))
o.append(box(50, 210, 130, 56, 'purple', '3D tracking', 'Kalman, one ID'))
o.append(box(200, 210, 130, 56, 'purple', 'Classifier', 'Flight + looks'))
o.append(box(350, 210, 130, 56, 'purple', 'Physics rules', 'Balls, balloons'))
o.append(box(500, 210, 130, 56, 'coral', 'Alarm levels', 'Level + reason'))
o += [line(182, 238, 197, 238), line(332, 238, 347, 238), line(482, 238, 497, 238)]
# outputs and the operator
o.append(group(30, 316, 620, 124, 'Optional: behaviour, operator, turret', lx=110))
o.append(box(50, 356, 130, 56, 'gray', 'Turret', 'Optional zoom cam', dash=True))
o.append(box(350, 356, 130, 56, 'coral', 'Zones + events', 'Loiter, approach'))
o.append(box(500, 356, 130, 56, 'amber', 'Operator', 'Drone / not drone'))
o.append(path('M115 268 L115 352', dash=True))                                   # track cues the turret
o.append(path('M515 268 L515 300 L415 300 L415 352'))                            # tracks + levels -> zones
o.append(line(482, 384, 497, 384))                                               # events -> operator
o.append(line(550, 268, 550, 352))                                               # level + why -> operator
o.append(path('M605 354 L605 270', col='#BA7517'))                               # decision -> alarm (evidence)
o.append(text(612, 322, 'decision', 11, '#854F0B'))
o.append(text(612, 336, 'as evidence', 11, '#854F0B'))
o.append(path('M565 414 L565 462 L265 462 L265 270', dash=True, col='#BA7517'))   # labels -> retraining
o.append(text(290, 456, 'logged decisions = labels for retraining the classifier', 11, '#854F0B'))
# legend
y = 492
for k, (ramp, lab) in enumerate([('teal', 'per camera, every frame'), ('purple', 'per tracked object, all cameras'),
                                 ('coral', 'what the operator sees'), ('amber', 'human in the loop')]):
    x = 50 + (k % 2) * 300; yy = y + (k // 2) * 22
    f, s, _, _ = C[ramp]
    o.append(f"<rect x='{x}' y='{yy}' width='14' height='14' rx='3' fill='{f}' stroke='{s}'/>")
    o.append(text(x + 20, yy + 11, lab))
head = (f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}'>"
        "<defs><marker id='a' viewBox='0 0 10 10' refX='8' refY='5' markerWidth='6' markerHeight='6' orient='auto-start-reverse'>"
        "<path d='M2 1L8 5L2 9' fill='none' stroke='context-stroke' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'/></marker></defs>"
        f"<rect width='{W}' height='{H}' fill='#ffffff'/>")
out = Path(__file__).resolve().parents[2] / 'docs' / 'assets' / 'architecture_v2.svg'
out.write_text(head + ''.join(o) + '</svg>\n')
print('wrote', out)
