# Vision-based Ball-on-Plate System
A project to develop a vision-based control system that balances and positions a ball on a tilting plate.

## Demo
[Watch the PID video](asset/PID.mp4)         
[Watch the RL video](asset/RL.mp4)

## Overview

The system aims to use a camera to estimate the ball's position and control the plate's inclination to guide the ball toward a desired position.
MuJoCo is used to support simulation and testing before experiments on the physical system.

## Project Goals

- Detect and track the ball using camera images.
- Develop and evaluate ball-position control algorithms.
- Simulate the mechanical system in MuJoCo.
- Integrate motor control with the physical platform.
- Validate system performance through experiments.

## Packages

| Package | Function |
| --- | --- |
| `computer_vision` | Captures camera frames, tracks the ball, and maps image coordinates to plate coordinates. |
| `pid` | Computes the desired ball acceleration using PID feedback control. |
| `inverse_kinematics` | Converts desired ball acceleration into plate orientation and motor joint targets. |
| `simulation` | Provides MuJoCo utilities for mechanism simulation, actuator motion, and collision checking. |
| `command_to_motor` | Sends motor targets to the Monster8 controller and handles serial communication. |
| `rl` | Trains and evaluates vision-based reinforcement learning policies. |
| `mujoco_components`| Contains MuJoCo model definitions and assets for simulating the ball-on-plate mechanism. |
|`3D_Model`| Contains CAD models and mechanical design files for the physical platform. |

## OnShape
[OnShape Model](https://cad.onshape.com/documents/8e2e12799c0f49f2feceb777/w/cc7897e1f200de1cc5deb3a8/e/8bd6fac3aadaf8aea2dd100a)              

<img width="1087" height="677" alt="onshape" src="https://github.com/user-attachments/assets/56e3cb3e-5e43-4adb-be22-dbb1ce0b0ed0" />

## Hardware Components

| Component | Model | Quantity |
| --- | --- | --- |
| Motor driver | MKS SERVO42C | 3 |
| Stepper motor | NEMA17 | 3 |
| Camera | EMEET C100 4K | 1 |
| Controller Board | MKS Monster8 v2 | 1 |

## Reinforcement Training

https://github.com/user-attachments/assets/44a4a48a-e1e3-4164-83ed-8f5c714c06ff

## Installation

Install Miniconda or Anaconda, then run:

```bash
git clone https://github.com/hongson5/Vision-based-Ball-on-Plate-System.git
cd Vision-based-Ball-on-Plate-System

conda create -n ball-on-plate python=3.11 -y
conda activate ball-on-plate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```



