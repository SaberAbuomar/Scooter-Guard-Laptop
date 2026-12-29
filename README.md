# LiGuard · Scooter collision warning

How do you tell the difference between a car closing in on a scooter and one passing alongside it? Both can approach at the same speed. LiGuard estimates whether their paths overlap.

**[Run the motion replay](liguard.py)** · [Regression tests](test_liguard.py) · [Original laptop prototype](https://github.com/SaberAbuomar/Reposit)

## Try it without a camera

This standalone example extracts the tracking and prediction math from the OAK-D Lite prototype. You only need Python 3.10+ and NumPy. Run the following from the repository root.

```sh
python -m pip install numpy
python liguard.py
```

Both simulated cars start 10 m behind the scooter and close at 3 m/s. After two seconds, the model has 21 observations of each car.

| Lateral offset | Time until predicted overlap | Score out of 100 | Alert |
| --- | --- | --- | --- |
| 0 m · Direct approach | 1.1 s | 98 | Yes |
| 5 m · Passing alongside | No overlap in 6 s | 0 | No |

Try changing the offset or making the car move away. Negative speed means the gap is growing.

```sh
python liguard.py --offset 2 --speed 3
python liguard.py --offset 0 --speed -2
```

## How it works

1. **Estimate velocity.** Fit a line to recent lateral and depth readings. Discard unstable measurements and reset the track after a gap.
2. **Project the footprints.** Check the car and scooter rectangles every 0.1 seconds over the next six seconds. The scooter footprint includes a 0.3 m margin on each side.
3. **Decide when to warn.** For a car, require a predicted overlap and a score of at least 45 for 0.1 seconds. An isolated reading cannot trigger an alert.

## What I tested on the physical prototype

I proposed LiGuard and checked the rear-facing OAK-D Lite against tape measurements. Two readings were 2.40 m versus 2.134 m and 1.90 m versus 1.676 m. Those checks informed a provisional correction for that camera. The simulation above uses synthetic positions and does not measure camera accuracy.

## Run the tests

```sh
python -m pip install pytest
python -m pytest -q
```

The tests cover direct approaches, offset passes, lateral crossings, turning, gaps in tracking and the time needed to confirm a warning. To report a surprising result, include the command, the output and the behavior you expected.

> **Experimental prototype.** The score is a heuristic. It does not represent a collision probability. The model assumes short-term constant motion and simplified object sizes. Do not rely on it for riding decisions.
