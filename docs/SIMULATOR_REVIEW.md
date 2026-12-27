# Technical Review – RC Car Simulators

## 1. Purpose

The purpose of this review is to compare existing simulation platforms for the Amazing Race project.

The selected simulator should support autonomous RC car driving, camera input, steering control, and speed control.

## 2. Simulator Comparison

### DonkeyCar Simulator
- Designed for small autonomous RC cars.
- Supports camera-based driving.
- Supports Python-based steering and throttle control.
- Available for Windows.
- Limitations: The default tracks and vehicle behavior may differ from the real assignment.

### Webots
- General robotics simulation platform.
- Supports cameras and Python controllers.
- Allows customization of the simulation environment.
- Limitations: Requires additional setup to model our RC car and track.

### CARLA
- Advanced autonomous driving simulator.
- Provides realistic vehicle and camera simulations.
- Limitations: High hardware requirements and unnecessary complexity for a miniature RC car project.

### Gym-Duckietown
- Designed for autonomous lane-following experiments.
- Provides camera observations and control interfaces.
- Limitations: The robot dynamics and environment differ from our physical RC car.

## 3. Preliminary Selection

DonkeyCar Simulator is our initial candidate because it provides a practical starting point for camera-based autonomous RC car control.

The final choice will depend on installation, testing, compatibility with our computer, and similarity to the actual RC car.

## 4. Next Steps

1. Check system and Python compatibility.
2. Install and run the candidate simulator.
3. Test steering and throttle controls.
4. Retrieve simulated camera frames.
5. Compare the simulation with the real FPV video.
6. Confirm or revise the simulator selection.

## 5. Final Decision

We connected to the DonkeyCar simulator from Python and used it for the first camera, steering and throttle tests. Its track and car differ from ours, so for the final tuning we wrote our own simulator. It uses a map of our real board, rebuilt from a recorded lap, and the turning strength and delay measured on the real car.

## 6. References

- https://docs.donkeycar.com/guide/simulator/
- https://cyberbotics.com/
- https://carla.org/
- https://github.com/duckietown/gym-duckietown

## 5. Final Decision

After the first experiments with DonkeyCar we wrote our own small simulator, `simulator/simulate_board.py`. DonkeyCar's tracks, camera view and car behaviour were too different from ours. Our simulator uses a map of the real board, the same camera view, and the turning strength, delay and speed measured on the real car, so the same driving code runs in it unchanged.
