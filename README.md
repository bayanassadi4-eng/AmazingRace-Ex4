# The Amazing Race – Ex4

An autonomous mini RC car. A laptop reads the car's live camera, finds the road with OpenCV, and sends steering and speed commands back over Wi-Fi. Nobody touches the controls during a run.

![One real lap, from above and from the car's camera](docs/demo.gif)

*One real lap, three times faster than real time. Top: the board from above. Bottom: the car's camera with the line the program found.*

## Result

The requirement is one lap in under 60 seconds. In this run the car drove for 60 seconds on its own and completed **two laps, 29 and 25 seconds**, without touching the black lines.

**Watch the full run: [`results/run_both_views.mp4`](results/run_both_views.mp4)** – both cameras in one video, at the same moment.

| File | Content |
|---|---|
| [`results/run_both_views.mp4`](results/run_both_views.mp4) | The view from above and the car's camera together, at real speed |
| [`results/run_overlay.mp4`](results/run_overlay.mp4) | The car's camera with the detected line, steering and speed drawn on it |
| [`results/run_original.mp4`](results/run_original.mp4) | The car's camera without drawings |
| [`results/run_commands.csv`](results/run_commands.csv) | Time, frame, wheel and power for every video frame |

All four files show the same run (27 December, 18:06, default settings). The two cameras were lined up by comparing the car's turns in both videos. People in the background of the car's camera are blurred for privacy; the program itself worked on the full picture. The overlay was drawn after the run, from the recording and the logged commands.

Other real runs on the same day:

| Run | Direction | Lap | Result |
|---|---|---|---|
| 15:27 | clockwise | about 26 s | 60 s, two laps |
| 15:29 | counter-clockwise | about 27 s | 60 s, two laps |
| 16:23, video stuttering | clockwise | about 32 s | 60 s, almost two laps |

The 15:27 and 15:29 runs used the version just before the final one. The final version adds one thing: it drives calmly while the video stutters. An earlier run at 15:26 left the board during such a stutter, which is why we added it.

## Run it

Python 3 on Windows, laptop connected to the car's Wi-Fi:

```
pip install -r requirements.txt
python drive_final.py --trial --seconds 60
```

1. Put the car on the board with the dashed line in front of it.
2. Wait until the window says **READY**, then press **1**.
3. **SPACE** stops the car at any time. Stay next to it.

`--pace 1.3` drives slower and is the safest choice. The default is 2.4.

### From a phone

```
python web_app.py --seconds 60
```

Open the printed address on a phone in the same Wi-Fi. The page shows the live picture with START and STOP buttons. If the phone disconnects during a run, the car stops.

### Without the car

```
python simulator/simulate_board.py          drive a simulated lap on a map of our board
python -m unittest discover tests           run the tests
```

## How it works

![What the program sees in a bend](docs/overlay.jpg)

1. **Find the marks.** Black marks on the white board are separated by size, darkness and colour, so carpet, furniture and yellow room light rarely confuse it. Short marks are dashes and long ones are the solid black lines.
2. **Picture to floor.** A flat-floor camera model turns pixels into positions on the board. The unit is one lane width.
3. **Remember.** In sharp bends the dashes leave the picture. They are remembered and moved along with the car.
4. **Plan.** The program tries hundreds of possible drives, each inside the car's real turning limits, and picks the one that stays closest to the dashed line and away from the black lines.
5. **Look ahead in time.** The picture is old by the time its command reaches the wheels, so the plan starts from where the car will be by then.
6. **Control the speed.** Speed is measured from how the dashes move. The car slows down for bends and speeds up on straights. When the video stutters, it slows down until the pictures come regularly again.
7. **Line lost?** The car slows down and uses the solid black line, or keeps turning the way the road was bending, until it sees the dashes again.

```mermaid
classDiagram
    class Camera {
        to_ground(pixels)
        to_image(points)
    }
    class Pilot {
        dashes
        solid
        step(picture, time) command
        measure(dashes, time)
        control_pace(command, time)
        draw(picture)
    }
    class LaneMemory {
        path
    }
    class Remote {
        START and STOP from the phone
    }
    class Simulation {
        picture()
        move(command, power)
        run(laps)
    }
    class Board
    Pilot *-- Camera
    Pilot *-- LaneMemory
    Remote ..> Pilot : runs the live loop
    Simulation *-- Pilot
    Simulation --> Board
```

## Safety

The car stops when SPACE is pressed, when time is up, when the video is lost or frozen, when sending fails, when a red object is in front of it, or when a large dark object is close to its path. It never drives in reverse, and motor power is limited.

## Requirements

| | Requirement | Where |
|---|---|---|
| FR1 | Video input | `stream` in `drive_final.py` |
| FR2 | Lane centre detection | `find_paint` – the dashed line between the two lanes |
| FR3 | Steering | `plan`, `Pilot.step` |
| FR4 | Speed | `Pilot.control_pace` |
| FR5 | Simulation | `simulator/simulate_board.py` |
| FR6 | Autonomous driving | `live`, `run_test` |
| FR7 | Video overlay | `Pilot.draw` |
| FR8 | Results recording | `results/`; every run also saves a video and a log |
| FR9 | Phone interface | `web_app.py` |

Full text: [`docs/SRS.md`](docs/SRS.md). Simulator comparison: [`docs/SIMULATOR_REVIEW.md`](docs/SIMULATOR_REVIEW.md).

## Tuning and tests

There is no machine learning. We tuned the program by recording real runs, replaying them offline and measuring what happened: the real turning strength, the delay between picture and wheels, and the speed at each motor power. The simulator uses these measurements, together with a board map rebuilt from a recorded lap.

Simulated lap at the default pace:

| Simulated car | Lap | Largest distance from the dashed line |
|---|---|---|
| As measured | 24 s | 0.38 lane widths |
| Stronger motor | 23 s | 0.25 |
| Weaker steering, more delay | 26 s | 0.40 |

The black lines are 1.00 away. A good simulated lap does not prove a good real one.

## Known limits

- The final version is tuned for our board: white, with short dashes. On other boards (pink, or with long dashes far apart) it does not drive reliably.
- The car follows the **dashed line between the lanes**, so it drives on both sides of it.
- The sharp left bend is the hardest place, because the car turns less to the left than to the right.
- A stuttering video makes the lap slower. Keep the laptop close to the board.
- Steering commands go up to ±100. With ±45 the car could not turn tightly enough for our board.
- If the camera is bumped and its angle changes, distances are wrong and driving gets worse.
- `drive_final.py` still contains parts of an earlier lane tracker that are no longer used.
