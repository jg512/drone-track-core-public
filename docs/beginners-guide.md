# Beginner's guide

[← Back to the README](../README.md) · Next: [Architecture](architecture.md)

This page explains what `dronetrack` does and why, without assuming you know anything about computer vision or
machine learning. If a word is new to you, it is explained the first time it appears.

## The problem

A school, a hospital or a power plant wants to know when a drone flies over it. They can afford a few normal security
cameras and a small computer, but not radar or a GPU server.

That sounds easy until you look at the video. A drone 100 m away is three or four pixels wide: a dark dot. In the same
picture there are birds (also dark dots), leaves moving in the wind, people walking, cars, rain, clouds. A system that
shouts "drone!" at every dot is useless, because people stop listening after the third false alarm. A system that is
too careful misses the real one.

So the whole design is about two fears: **missing a drone** and **raising a false alarm**.

## The big idea: decide slowly, in several small steps

No single step has to be clever. Each step throws away the obvious junk and hands the rest to the next step, which
spends more effort on fewer things. By the end, the system has watched each object for several seconds from several
angles, and only then does it say "drone".

Think of a security guard: first they notice something moving, then they look more closely, then they follow it for a
while, and only then do they call for help.

<p align="center"><img src="assets/architecture.svg" width="680" alt="The pipeline"></p>

## Step 1: find things that move (motion × contrast)

**What it does.** For every camera image, it looks for pixels that **changed** since a moment ago (motion) and that
form a **small spot that stands out** from its surroundings (contrast). A pixel has to pass both tests. The result is
a short list of interesting spots, called *candidates*: usually up to 30 per frame.

**Why.** A drone in the sky is small and it moves. Checking "small and moving" is very cheap, so we can do it on
every pixel of every frame on a small computer. Big moving things (a person close to the camera, a car) are handled
on their own small budget, so they can never push a faraway drone out of the list. Pixels that are always restless,
such as trees or water, need a stronger signal before they count.

**What it misses.** A drone that hangs perfectly still in the air does not move, so this step can lose it. Later steps
help: once a drone is being tracked, the system keeps looking at the spot where it should be.

## Step 2: take a closer look (the tiny CNN)

**What it does.** For each candidate, a small *neural network* looks at a 24×24 pixel patch from three moments in time
and gives a score: does this look like a small flying object, or like a leaf, a reflection or noise?

A *CNN* (convolutional neural network) is a kind of machine-learning model that is good at recognising patterns in
images. It learns from examples: we showed it thousands of crops of drones and of junk (people, cars, branches, snow,
headlights) until it learned the difference.

**Why tiny?** Big image networks (like the well-known YOLO family) need a graphics card or a lot of CPU time. Ours is
140 KB and only looks at the 30 candidates, not the whole image, so it runs in a few milliseconds. We also tested a
YOLO model: it was 6 to 14 times more expensive, and when it saw footage it was not trained on, it found fewer than
half of the drones. Our cheap two-step approach found 98% (our CNN had seen other footage of the same flight, so
that comparison flatters us a little; the [architecture page](architecture.md) has the fair version).

## Step 3: follow each object (fusion and tracking)

**What it does.** The candidates from all cameras go into one *tracker*. The tracker keeps a list of objects, each
with an ID, a position and a speed. Every new detection is either matched to an existing object or starts a new one.

The heart of the tracker is a **Kalman filter**. It is a classic method (from 1960, used in everything from Apollo to
phone GPS) that keeps a best guess of where something is, plus how unsure it is about that guess. Each new measurement
makes the guess better. It also predicts where the object will be in the next frame, which helps with matching and
lets the tracker bridge short gaps when the drone is not seen for a moment.

**Why several cameras?** One camera only knows the *direction* to an object, not how far away it is. Two cameras
looking from different places can *triangulate*: where the two lines of sight cross, that is where the object is.
That gives real-world position, height and speed in metres, which tells you a lot: a "bird" flying at 70 m/s is a
plane, a "drone" at 1 m height is a person.

The idea of one filter fed by many cheap cameras comes from biology research, where scientists track flying insects in
3D (see [References](references.md)). We use the same structure, made robust for outdoor scenes.

## Step 4: judge each track over time (classification)

**What it does.** For each tracked object, the system computes a set of numbers, called *features*, every half second:
how fast it moves relative to its size, how it turns, how smooth its path is, how its brightness flickers (rotors and
wing beats flicker differently), and how the CNN scores have looked so far. A small machine-learning model (gradient
boosted trees) turns these features into "how drone-like was the last second?".

**Why over time?** One frame of a 3-pixel dot cannot tell a drone from a bird. But a drone flies differently: it can
stop, hover and change direction sharply, and it doesn't flap. Watching how something moves over seconds is the most
reliable signal you have at long range. Research groups found the same (see [References](references.md)).

**Adding up evidence.** Each half-second's verdict is added to a running score, like a scale tipping slowly. The
method is called *SPRT* (sequential probability ratio test, from 1945). Only when the evidence reaches 99 to 1 does
the system raise an alarm. At 9 to 1 it marks the object as WATCH quietly, so an operator can look without an alarm
going off. This is why a single odd frame never causes an alarm.

## Step 5: common sense (physics rules)

**What it does.** Some things fool any classifier, so simple physics catches them:

* **On the ground**: if an object stays below 3 m (people, cars, dogs), it is not a drone alarm.
* **Thrown**: an object that falls exactly like gravity says (a ball, a thrown stick) is a thrown object.
* **Balloon**: an object that only climbs steadily and drifts straight is probably a balloon.
* **Grass and bushes**: something seen by only one camera, below the skyline, is kept quiet until it really looks
  like a drone.

These rules never delete anything: they lower the alarm level and say why. And once an object has done something only
a powered aircraft can do (hover, stop climbing at height, brake hard), it can never be called a ball or balloon again.

**Why rules and not more machine learning?** Physics does not need training data and works the same everywhere.
We had no videos of thrown balls or balloons to learn from, but gravity is the same in every one of them.

## Step 6: tell a human (alarm levels)

The output for each object is one of a few levels:

| Level | Meaning |
|---|---|
| flying object | something is in the air, not judged yet |
| WATCH | starting to look like a drone; quiet, for the operator to glance at |
| possible drone | enough evidence for a warning |
| DRONE | strong evidence: alarm |
| ground / thrown / balloon / landed | known non-threat, with the reason |

Every level comes with its reason ("hovered 0.3 m/s at 35 m", "below 3 m with 95% confidence") so a person can check
the decision instead of trusting a black box.

## Optional: the turret

A turret is a zoom camera on a motor. Once the fixed cameras have found something, the turret can point at it for a
closer look. Because the turret moves, the motion trick from step 1 no longer works (everything moves). So the turret
follows the object by its appearance instead. It only points a camera; it never controls anything else.

## Optional: where will it be in ten seconds? (the path forecaster)

An operator does not only want to know where a drone is, but whether it is about to fly over the fuel depot. The
simple answer is to draw a straight line ahead. Drones turn, so the line is soon wrong, and a line does not say how
wrong it might be. The forecaster is a small neural network that looks at the last 3 seconds of a track and gives
the likely position 1 to 20 seconds ahead, together with a region the drone should be in 9 times out of 10. The
operator console draws many possible paths from it and counts how many end up inside a zone: "7 in 10 paths enter
the restricted area" is something a person can act on.

It learned from thousands of simulated flights and three recorded ones. On the real flight we test it on, the
9-in-10 region holds; all of that is one drone over one field, and [Limits](limits.md) says what is not known.

## Optional: a recorded clip from one hand-held camera

Everything above is built to be careful: wait, collect evidence, then speak. For a recorded clip that is scored box
by box, waiting costs points, because the first frames of every object are missing. A second, plain tracker
(`mot2d.py`) therefore runs over the detections of the whole clip, and afterwards goes back and fills in each
object from the first frame it was seen. Which objects count is still decided by the careful pipeline. This helps on
some clips and not on others; a tiny drone filmed by a shaking hand in front of trees is still not found.

## How we know it works

We tested on public video from five research datasets and never tuned settings to make a particular dataset look good.
Where possible, a part of each dataset was locked away and only scored once at the end. The numbers are in
[Results](results.md); the honest list of weak spots is in [Limits](limits.md).

## Where to go next

* [Architecture](architecture.md): the parts and the reasons, one level deeper.
* [Using it](using-it.md): run it on your own video.
* [Notebook 06](../notebooks/06_end_to_end_pipeline.ipynb): watch every step on a real 4-camera flight, with pictures.
* [How it works](how-it-works.md): every technical detail.
