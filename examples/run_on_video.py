"""Run dronetrack on any video from one fixed camera and write an annotated copy.

    python examples/run_on_video.py input.mp4 output.mp4 [--hfov 60]

Boxes keep one colour per track. The label says what the system currently thinks the object is:
'1-cam' (seen, not judged yet), WATCH, POSSIBLE DRONE, DRONE, or a nuisance label (ground, balloon?, ...).
With one camera there is no distance, so tracks are directions only.
"""
import argparse
import cv2
import dronetrack as dt

COLOURS = [(0, 200, 255), (0, 255, 0), (255, 120, 0), (255, 0, 255), (0, 128, 255), (255, 255, 0), (160, 80, 255)]   # 7: a prime, so nearby IDs differ
NAMES = {'unconfirmed_object': '1-cam', 'flying_object': 'flying', 'WATCH': 'WATCH', 'possible_drone': 'POSSIBLE DRONE',
         'DRONE': 'DRONE', 'DRONE_single': 'DRONE', 'balloon_object': 'balloon?', 'landed_object': 'landed'}
QUIET = {'ground_object', 'thrown_object', 'background_clutter'}

ap = argparse.ArgumentParser()
ap.add_argument('input'); ap.add_argument('output'); ap.add_argument('--hfov', type=float, default=60.0)
a = ap.parse_args()
cap = cv2.VideoCapture(a.input)
W, H, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 25.0
pipe = dt.Pipeline.single_camera(W, H, hfov_deg=a.hfov)
out = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
f = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = f / fps
    pipe.process(0, t, frame)
    for o in pipe.objects(t):
        px = o['per_camera'][0]['pixel']
        if px is None or o['level'] in QUIET:
            continue
        x, y = int(px[0]), int(px[1]); c = COLOURS[o['id'] % len(COLOURS)]
        cv2.rectangle(frame, (x - 12, y - 12), (x + 12, y + 12), c, 2)
        cv2.putText(frame, f"ID{o['id']} {NAMES.get(o['level'], '')}", (x - 12, y - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    out.write(frame); f += 1
out.release()
print(f'wrote {a.output} ({f} frames)')
