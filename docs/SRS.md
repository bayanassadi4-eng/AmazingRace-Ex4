# Software Requirements Specification (SRS)

## The Amazing Race – Ex4

**Course:** Object-Oriented Programming

**Project:** Autonomous RC Car Racing System

**Status:** Updated for submission

## 1. Introduction

The purpose of this project is to develop an autonomous driving system for a miniature RC car.

The system will process FPV camera video, detect the lane center, and calculate steering and speed commands automatically.

## 2. Functional Requirements

**FR1 – Video Input**

The system shall support video input from an FPV RC car camera.

**FR2 – Lane Detection**

The system shall detect and mark the center of the driving lane in real time.

**FR3 – Steering Control**

The system shall calculate steering commands to keep the car within the lane.

**FR4 – Speed Control**

The system shall calculate forward speed commands. Reverse driving is not required.

**FR5 – Simulation**

The system shall use a simulator that approximates the physical car, track, and camera perspective.

**FR6 – Autonomous Driving**

The system shall control the car without human intervention during autonomous operation.

**FR7 – Video Overlay**

The system shall display the detected lane center, steering command, and speed command on the video.

**FR8 – Results Recording**

The system shall record:
- Original video
- Video with overlay
- CSV file containing time, frame, wheel, and speed commands at the original video frame rate

**FR9 – User Interface**

The system shall provide a simple web-based smartphone interface.

## 3. Performance Requirements

- The car shall complete at least one full lap in under 60 seconds without leaving the lane.
- The system should maximize the number of successful laps within one minute.
- Video processing and control decisions should operate in real time.

## 4. Simulation and Training

The project shall define:
- A simulation environment
- A control algorithm
- A training or tuning mechanism
- Performance benchmarks
- A testing strategy

The first experiments used the DonkeyCar simulator. The final version uses our own simulator (`simulator/simulate_board.py`), which has a map of the real board and the measured behaviour of the real car. The control algorithm is tuned from recorded runs; no neural network is trained.

## 5. Testing Requirements

The system shall be tested for:
- Lane detection accuracy
- Steering and speed command generation
- Autonomous driving in simulation
- Successful lap completion
- Recorded video and CSV correctness
- Live demonstration readiness

## 6. Project Scope

The initial project includes:
- Lane detection
- Steering and speed control
- RC car simulation
- Autonomous racing
- Results recording
- A simple web interface

Optional advanced extensions may include obstacle detection, object recognition, and collision avoidance.

## 7. Success Criteria

The minimum driving success criterion is completing one full lap in under one minute without leaving the track.

The project must also demonstrate the required video processing, simulation, and autonomous control capabilities.

## 8. Document Maintenance

This document will be updated whenever project requirements or design decisions change.