# Aircraft type (drone / airplane / helicopter): tried, not shipped

A 138 KB CNN on 32x32 grey crops (square, 1.6x the box's longer edge; boxes under 12 px skipped as not resolvable),
trained on the EDTH 2026 Challenge 1 train split (organisers' data, not in this repo). It was meant as a display-only
label on a track, never an input to alarms.

    python data.py /path/to/challenge-1-cuas-tracking    # crops -> train.npz / valid.npz
    python train.py loco                                  # leave one clip out on train
    python train.py final                                 # train on all train clips, score valid once

| check | result |
|---|---|
| leave-one-clip-out on train (11 clips) | drone clips: 7 of 8 voted right; helicopter and airplane clips: 0 of 4 |
| valid, scored once (6 clips with boxes >= 12 px) | drone 3 of 4 clips; airplane clip 19 -> "drone"; helicopter clip 20 -> "drone"; frame recall drone 0.69, airplane 0.25, helicopter 0.28 |

Why it fails: the train split has helicopters in 2 clips and airplanes in 2 clips, so a held-out aircraft clip is
always a new scene, a new size and a new background. That is too little data for a type label that generalises;
more varied footage per class is needed before this is worth shipping.
