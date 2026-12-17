# Air Writing

**Write and draw in the air with your hands.**

Air Writing is a Python computer vision project that explores a natural way to interact with a digital canvas. Using a webcam, the application tracks hand movements in real time and translates gestures into on-screen drawing.

## Overview

This project combines computer vision, hand tracking, and human–computer interaction to experiment with touchless input. It is part of my personal development portfolio, with a focus on practical applications of artificial intelligence and interactive software.

### Features

- Real-time webcam input and hand tracking.
- Gesture-based drawing and writing on a digital canvas.
- A touchless interface for experimenting with natural interaction.
- Python-based implementation suitable for further experimentation.

## Technology stack

| Technology | Purpose |
| --- | --- |
| Python | Application logic |
| OpenCV | Webcam capture and image processing |
| MediaPipe | Hand tracking and landmark detection |
| NumPy | Numerical operations and image data processing |

## Getting started

### Requirements

- A computer with a working webcam.
- A Python version compatible with the project's dependencies. Python 3.12 is a suggested starting point.
- Git (to clone the repository).

### Installation on Windows

Clone the repository and enter its directory:

```powershell
git clone https://github.com/BOBLOBCAT/Air_Writing.git
Set-Location Air_Writing
```

Create an isolated Python environment:

```powershell
py -3.12 -m venv .venv
```

Install the expected computer vision dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install opencv-python mediapipe numpy
```

The dependency list is a starting point for the current prototype. Additional packages may be required by the script.

### Run the application

```powershell
.\.venv\Scripts\python.exe .\air_writing_pro_2.py
```

Make sure that your webcam is enabled and that other applications are not preventing access to it. Position your hand within the camera's field of view in a well-lit environment and use the gesture controls implemented in the application.

## Development roadmap

Planned areas of improvement:

- More reliable tracking under different lighting conditions.
- Improved gesture recognition and reduced accidental drawing.
- Smoother strokes and lower input latency.
- Additional drawing tools and customization options.
- Better setup documentation and reproducible dependency versions.

## Contributing

Feedback, bug reports and suggestions are welcome through GitHub Issues. For code contributions, fork the repository, make your changes and open a pull request. Please describe what changed and how you tested it.

## License

This project is distributed under the **GNU General Public License v3.0 (GPL-3.0)**. See [LICENSE](LICENSE) for the full terms. Third-party dependencies and assets remain subject to their own licenses.

## Author

**BOBLOBCAT** — ASIX student interested in cybersecurity, cloud computing, software development, AI and automation.

[GitHub profile](https://github.com/BOBLOBCAT) · [Project repository](https://github.com/BOBLOBCAT/Air_Writing)
