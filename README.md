# Phone Usage Detection System

A Python script that monitors your webcam during study sessions and alerts you when phone usage is detected.

## Features

- Real-time phone detection using webcam
- Computer vision-based detection (edge detection and contour analysis)
- Customizable alert sound
- Sensitivity tuning
- Alert cooldown to prevent spam
- Frame statistics and session summary

## Installation

### 1. Clone/Download the project
```bash
cd /home/ziki/Projects
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

**Requirements:**
- Python 3.7+
- OpenCV (cv2)
- Pygame (for sound)
- NumPy

## Usage

### Basic Usage (without sound)
```bash
python phone_detector.py
```

### With Alert Sound
```bash
python phone_detector.py --sound /path/to/alert.wav
```

### Adjust Sensitivity (0.0-1.0, default 0.5)
Higher values = more sensitive to detection
```bash
python phone_detector.py --sound alert.wav --sensitivity 0.7
```

### Adjust Alert Cooldown (seconds, default 3)
Minimum time between consecutive alerts
```bash
python phone_detector.py --sound alert.wav --cooldown 5
```

### Full Example
```bash
python phone_detector.py --sound alert.wav --sensitivity 0.6 --cooldown 4
```

## Controls During Monitoring

- **Q** - Quit the program
- **R** - Reset detection counter

## Supported Audio Formats

- WAV (.wav)
- OGG (.ogg)
- FLAC (.flac)
- MP3 (.mp3 - requires ffmpeg)
- MIDI (.mid)

## How It Works

The detector uses multiple computer vision techniques:

1. **Edge Detection** - Identifies sharp boundaries in the frame (typical of phone edges)
2. **Contour Analysis** - Analyzes shapes to find phone-like rectangles
3. **Bright Area Detection** - Detects lit phone screens
4. **Aspect Ratio Matching** - Filters for phone-like dimensions (typically 0.35-1.2)

When the combined confidence score exceeds the sensitivity threshold, the phone is considered "in use" and an alert is triggered.

## Performance Tips

- **Better lighting** improves detection accuracy
- **Adjust sensitivity** based on your environment (higher in bright rooms, lower in dim rooms)
- **Use high-quality alert sound** for immediate awareness
- **Test the sensitivity** before actual study sessions

## Troubleshooting

**Webcam not detected:**
- Check if your camera is working: `ls /dev/video*` (Linux)
- Ensure no other application is using the camera

**Poor detection:**
- Improve lighting conditions
- Adjust sensitivity parameter
- Make sure the phone is clearly visible to the camera

**Sound not playing:**
- Verify the audio file path is correct
- Check if the file format is supported
- Ensure your system sound is working
- Check file permissions

## Tips for Best Results

1. **Position your webcam** at chest level, facing you directly
2. **Good lighting** helps significantly with detection
3. **Start with default sensitivity** (0.5) and adjust based on results
4. **Test with different alert sounds** to find what works best for you
5. **Use during actual study** to calibrate the settings

## Example Alert Sounds

You can use free alert sounds from:
- freesound.org
- zapsplat.com
- soundbible.com

## License

Free to use and modify

## Notes

- This script requires a working webcam
- Runs continuously until you press 'Q'
- Performance depends on your system specs and lighting
- The detection is based on visual patterns and may have false positives in certain conditions
# Anti-Distraction
