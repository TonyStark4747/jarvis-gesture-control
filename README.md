# JARVIS Gesture Recognition Control System

Control your Linux desktop with hand gestures through a webcam.

This computer vision project uses **OpenCV** and **MediaPipe** to detect hands and faces in real time, recognize gestures, move the mouse, control media playback, change volume, and pause media when you leave the screen.

## Demo highlights

- Real-time webcam hand tracking
- MediaPipe hand landmarks and gesture classification
- Touch-free virtual mouse
- Left click with a thumb–index pinch
- Right click with two fingers
- Cursor freeze with a fist
- Gesture-controlled media playback
- Two-hand volume control
- Face detection with automatic media pause/resume
- FPS, status, confidence, and help overlays
- Gesture stability checks and command cooldowns to reduce accidental actions

## Features

### Gesture recognition

The main recognizer can identify:

| Gesture | Meaning in the main app |
| --- | --- |
| Open palm | Toggle virtual mouse mode |
| Pointing finger | Focus Firefox when mouse mode is off |
| Peace sign | Switch windows with `Alt+Tab` |
| Three fingers | Play the next track |
| Four fingers | Play the previous track |
| Fist | Play/pause media when mouse mode is off |
| Thumbs up + second hand | Enter volume control mode |

The recognizer also classifies one, two, five, thumbs-up, and other finger-count patterns for on-screen feedback.

### Virtual mouse mode

Enable it with an open palm or by pressing `m`.

- Point with your index finger to move the cursor
- Pinch your thumb and index finger to left-click
- Raise index and middle fingers to right-click
- Make a fist to freeze the cursor temporarily
- Kalman filtering smooths cursor movement
- A reduced control zone makes edge movement easier to manage

### Two-hand volume control

- Hold a thumbs-up with one hand
- Move the other hand up to increase volume
- Move the other hand down to decrease volume
- Uses PulseAudio/PipeWire’s `pactl` command

### Face-aware auto-pause

- Detects whether a face is visible
- Shows `Watching [OK]` while you are present
- Pauses media after the configured absence threshold
- Resumes media when your face returns
- Toggle it with `p`

## Gesture-to-command cheat sheet

| Input | Action |
| --- | --- |
| `m` | Toggle mouse mode |
| `p` | Toggle face auto-pause |
| `h` | Show/hide the help overlay |
| `q` | Quit |
| Palm | Toggle mouse mode |
| Pointing | Focus Firefox |
| Peace | Switch window |
| Three | Next track |
| Four | Previous track |
| Fist | Play/pause |

Commands are only triggered after a gesture remains stable across multiple frames, with a cooldown between commands.

## Requirements

- Linux desktop session
- Python 3.9+
- Webcam
- Working display session (`DISPLAY` is set to `:0` by the main script)
- `playerctl` for media playback
- `pactl` for volume control
- `xdotool` for mouse clicks and window switching
- `wmctrl` for focusing Firefox

Install the system tools on Debian/Ubuntu:

```bash
sudo apt update
sudo apt install playerctl pulseaudio-utils xdotool wmctrl
```

Install Python packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install opencv-python mediapipe pyautogui numpy
```

## Run the project

From the repository root:

```bash
cd cam
python3 main.py
```

The required MediaPipe model files are included in the repository. If a model is missing, the application attempts to download it automatically.

### Camera selection

Edit `cam/config.py` and change:

```python
CAMERA_INDEX = 0
```

Use `1`, `2`, or another camera index if your webcam is not the default device.

## Configuration

All key settings are in [`cam/config.py`](cam/config.py):

- Camera resolution and FPS
- Maximum number of tracked hands
- Detection, presence, and tracking confidence
- Finger angle thresholds
- Gesture stability and command cooldown
- Face absence timeout
- Volume step size and movement threshold
- MediaPipe model paths and download URLs

This makes it easy to tune the system for different lighting, cameras, screen sizes, and gesture styles.

## Project structure

```text
.
├── cam/
│   ├── main.py                 # Main JARVIS application
│   ├── config.py               # Central configuration
│   ├── gesture_recognizer.py   # Hand detection and classification
│   ├── mouse_controller.py     # Cursor, click, and smoothing logic
│   ├── auto_pause.py           # Face detection and media pause/resume
│   ├── hand_landmarker.task    # MediaPipe hand model
│   └── blaze_face_short_range.tflite
├── cam3.py                    # Earlier standalone gesture-control prototype
├── hand_landmarker.task       # Root-level hand model
├── blaze_face_short_range.tflite
└── jarvis_background.mp4      # Project media asset
```

## Alternative prototype

`cam3.py` is an earlier all-in-one prototype. It detects more gestures, displays them on screen, and uses an **L-shape held for about one second** to toggle detection. In that prototype, only the palm gesture triggers media play/pause.

Run it from the repository root with:

```bash
python3 cam3.py
```

## How it works

1. OpenCV captures and mirrors webcam frames.
2. MediaPipe extracts 21 landmarks for each detected hand.
3. Finger angles and landmark distances classify the gesture.
4. Stable gestures are checked against a short history buffer.
5. Linux desktop commands are called only after the gesture passes the stability and cooldown checks.
6. OpenCV renders landmarks, FPS, status, and instructions in the preview window.

## Troubleshooting

- **Camera does not open:** check camera permissions and try another `CAMERA_INDEX`.
- **Mouse clicks do not work:** install `xdotool` and verify that your desktop session allows simulated input.
- **Media does not respond:** install `playerctl` and make sure a compatible media player is running.
- **Volume does not change:** install `pactl` support and check the default audio sink.
- **Firefox does not focus:** install `wmctrl`; the command targets a window named `firefox`.
- **Gestures are unstable:** improve lighting, keep your hand inside the frame, or adjust the thresholds in `cam/config.py`.
- **Wayland limitations:** PyAutoGUI and `xdotool` may be restricted depending on your compositor and security settings.

## Safety notes

- Test mouse mode with an easy way to stop the program (`q` or `Ctrl+C`).
- The application can control the system cursor and issue global clicks.
- The face auto-pause feature controls media through `playerctl`; it does not lock or suspend the computer.

## Technology stack

`Python` · `OpenCV` · `MediaPipe Tasks` · `PyAutoGUI` · `NumPy` · `PulseAudio/PipeWire` · `playerctl` · `xdotool` · `wmctrl`

## Keywords

Gesture recognition · hand tracking · computer vision · MediaPipe · OpenCV · virtual mouse · touchless control · webcam control · hand gesture mouse · face detection · auto pause · Linux automation · Python AI project · human-computer interaction

## License

No license file is currently included. Add a license before accepting external contributions or redistributing the project.
