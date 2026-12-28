# The Amazing Race – Ex4

An autonomous mini RC car. A laptop reads the car's live camera, finds the road with OpenCV, and sends steering and speed commands back over Wi-Fi. Nobody touches the controls during a run.

![One real lap, from above and from the car's camera](docs/demo.gif)

*One real lap, three times faster than real time. Top: the board from above. Bottom: the car's camera with the line the program found.*

## The problem

A small RC car sends live video from the camera on its roof. Given only this video, the computer has to steer the car around the track, as many laps as possible in one minute, without leaving the lane and without any human help. One full lap in under 60 seconds is the minimum.

**In scope:** finding the middle line, steering, speed, a simulator, the overlay video, recording of every run, and a phone page to start and stop the car.

**Not in scope:** driving in reverse, avoiding obstacles, and racing against other cars.

## Result

In this run, recorded in class, the car drove for 60 seconds on its own and completed **two laps, 29 and 25 seconds**, without touching the black lines.

**Watch the full run: [`results/run_both_views.mp4`](results/run_both_views.mp4)** – both cameras in one video, at the same moment.

The view from above and the car's camera were lined up by comparing the car's turns in both videos.

### All recorded races

Every race has the original video, the overlay video, and a CSV with one row for every video frame: frame, time, wheel, power, measured speed and state.

| Race | Board | Laps | Files |
|---|---|---|---|
| 1. In class, 18:06 | ours | two laps: 29 s and 25 s | [original](results/run_original.mp4) · [overlay](results/run_overlay.mp4) · [CSV](results/run_commands.csv) · [both views](results/run_both_views.mp4) |
| 2. At home, 15:29 | ours, other direction | two laps, about 27 s each | [original](results/race2_original.mp4) · [overlay](results/race2_overlay.mp4) · [CSV](results/race2_commands.csv) |
| 3. In class, 17:08 | another white board | one lap, about 23 s; stopped by hand after 27 s | [original](results/race3_original.mp4) · [overlay](results/race3_overlay.mp4) · [CSV](results/race3_commands.csv) |
| Simulation | map of our board | one lap, 24 s | [overlay](results/simulation.mp4) · [CSV](results/simulation.csv) |

All races were on 27 December at the default pace. Race 2 used the version just before the final one. The final version adds one thing: it drives calmly while the video stutters. In race 3 the car came very close to a black line once, about 3 seconds after the start.

The background in the car's camera is blurred for privacy; the program itself worked on the full picture. The overlays were drawn after the runs, from the recordings and the logged commands.

## Run it

You do not need to know how to program. You need a Windows laptop, the car and the board.

**Once, while you have internet:**

1. Install Python from [python.org](https://www.python.org/downloads/). Tick **Add python.exe to PATH** in the installer.
2. On this page press **Code → Download ZIP** and unpack it.
3. Open the unpacked folder, type `cmd` in the address bar and press Enter. In the black window type:

```
pip install -r requirements.txt
```

**Every race:** connect the laptop to the car's Wi-Fi (`WL_FPV_CAR_...`), then type:

```
python drive_final.py --trial --seconds 60
```

1. Put the car on the board with the dashed line in front of it.
2. Wait until the window says **READY**, then press **1**.
3. **SPACE** stops the car at any time. Stay next to it.

`--pace 1.3` drives slower and is the safest choice. The default is 2.4.

### From a phone

The car's Wi-Fi may accept only one device, so the phone connects to the laptop:

1. Connect the laptop to the car's Wi-Fi.
2. Turn on the laptop's hotspot, and connect the phone to the network it prints:
```
powershell -ExecutionPolicy Bypass -File phone_hotspot.ps1
```
3. Start the phone page. A QR code opens; scan it with the phone's camera:
```
python web_app.py --seconds 60 --pace 1.3
```

The page shows the live picture with START and STOP buttons. If the phone disconnects during a run, the car stops.

**Tested with the real car on 28 December:** we started it twice from the phone. It followed the dashed line for the 10 seconds we had set ([overlay](results/phone_run_overlay.mp4) · [original](results/phone_run_original.mp4) · [CSV](results/phone_run_commands.csv)). The second time it stopped by itself after 8 seconds, because a small red object was on the road.

To open the same page in the laptop's own browser, without a phone:
```
python web_app.py --here --seconds 60
```

If the page does not load on the phone, the Windows firewall is blocking it: allow Python, or port 8000, for incoming connections. This needs an administrator account.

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

## Training

No neural network is trained. "Training" here means tuning the program from recordings, in a loop:

1. **Record** a real run. Every run saves its video and all commands.
2. **Replay** the recording offline and find the first moment where something went wrong.
3. **Measure** the car from the recordings: how strongly it turns for each command, how late the picture is, and how fast it drives at each motor power.
4. **Fix** the cause and drive it in the simulator, which uses the same measurements.
5. **Race** again on the real board, slowly first.

## Benchmark

A version is better if it finishes more laps in 60 seconds without crossing a black line.

| | Lap | Largest distance from the dashed line |
|---|---|---|
| Real car, race 1 | 25–29 s | did not touch a black line |
| Simulation: car as measured | 24 s | 0.38 lane widths |
| Simulation: stronger motor | 23 s | 0.25 |
| Simulation: weaker steering, more delay | 26 s | 0.40 |

In the simulation the black lines are 1.00 away. A good simulated lap does not prove a good real one.

## Testing

| Step | What is checked | How |
|---|---|---|
| 1. Unit tests | finding the line, steering direction, command format, safety stops | `python -m unittest discover tests` |
| 2. Simulation | full laps with three different simulated cars | `python simulator/simulate_board.py` |
| 3. Replay | a new version on old recordings, before it drives | recorded videos and logs |
| 4. Preview | the program sees the line; the car does not move | `python drive_final.py` |
| 5. Real race | a slow run first (`--pace 1.3`), then the normal pace | on the board, hand on SPACE |

## Known limits

- The program is tuned for white boards with short dashes. It also finished a lap on another white board (race 3), but it does not drive reliably on a pink board or when the dashes are long and far apart.
- The car follows the **dashed line between the lanes**, so it drives on both sides of it.
- The sharp left bend is the hardest place, because the car turns less to the left than to the right.
- A stuttering video makes the lap slower. Keep the laptop close to the board.
- Steering commands go up to ±100. With ±45 the car could not turn tightly enough for our board.
- While the phone is connected through the laptop's hotspot the video is slower, so use a slow pace (`--pace 1.3`). The recorded phone runs ended by the timer and by a safety stop; the STOP button itself was recorded only with a simulated camera.
- If the camera is bumped and its angle changes, distances are wrong and driving gets worse.
- `drive_final.py` still contains parts of an earlier lane tracker that are no longer used.

## Conclusion

The framework meets the main goal: in class the car drove two laps in one minute on its own, without touching a black line. Three things helped most: following the dashed line and remembering it when it leaves the picture, planning only drives that the car can really turn, and measuring the real speed from the video. The weak points are other kinds of boards, stuttering video, and the car's weak left turn. The next step would be to learn the look of a new board automatically before the start.

## Credits

- The control packet format comes from the course's starting point, [my-car-control](https://github.com/naomital/my-car-control).
- We used Claude, an AI assistant, to help write the code and documents, analyse the recordings and prepare the result videos. We drove and tested the real car ourselves.
