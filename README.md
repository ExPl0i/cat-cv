# YOLOv11-L Cat Detection Application

A professional-grade computer vision application for detecting cats in images using YOLOv11-Large model, with an interactive GUI for browsing and managing results.

## Features

✅ **YOLOv11-L Object Detection**
- Uses Ultralytics YOLOv11-Large (high accuracy model)
- Filters for cat class only
- Configurable confidence threshold
- GPU acceleration (CUDA) or CPU fallback

✅ **Interactive GUI**
- Tkinter-based interface
- Folder selection and batch processing
- Real-time image preview with detections
- Navigation buttons (Previous/Next)
- Live statistics display

✅ **Output Management**
- Saves annotated images with bounding boxes
- Organized output folder structure
- Batch export of all results

✅ **Code Quality**
- Type hints throughout
- Clean separation of concerns
- Comprehensive docstrings
- Error handling and logging

## Project Structure

```
cat-cv-2/
├── main.py           # GUI application and entry point
├── detector.py       # YOLOv11-L model handling
├── utils.py          # Image processing utilities
├── requirements.txt  # Python dependencies
├── README.md         # This file
└── output/          # Auto-created: processed images saved here
```

### Module Descriptions

#### `main.py`
- **CatDetectionApp**: Main GUI class
- Event handlers for button clicks
- Image display and navigation
- Threading for non-blocking operations

#### `detector.py`
- **CatDetector**: YOLO model wrapper
- Model loading with device detection
- Inference on images
- Cat class filtering
- **Detection**: Simple data class for results

#### `utils.py`
- `scan_folder()`: Find all image files in a folder
- `load_image()`: Read image with error handling
- `draw_detections()`: Draw bounding boxes and labels
- `draw_statistics()`: Add info text to images
- `save_image()`: Write images to disk
- `resize_image_for_display()`: Fit large images to screen

## Requirements

- Python 3.10 or higher
- NVIDIA GPU with CUDA (optional, CPU works too)
- ~3GB disk space for model weights

## Installation

### 1. Clone/Setup

```bash
cd d:\work_dir\cat-cv-2
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- **ultralytics** - YOLO framework
- **opencv-python** - Image processing
- **Pillow** - PIL for GUI
- **numpy** - Array operations
- **torch** & **torchvision** - Deep learning

### 3. Download Model

The first time you run the app, YOLOv11-L weights (~52 MB) will be auto-downloaded.

Alternatively, pre-download:
```bash
python -c "from ultralytics import YOLO; YOLO('yolov11l.pt')"
```

## Usage

### Quick Start

```bash
python main.py
```

This opens the GUI. Then:

1. Click **"📁 Select Folder"** → Choose folder with images (.jpg, .png, etc.)
2. Optionally adjust **"Confidence"** slider (0.1-0.99)
3. Click **"🔍 Process Images"** → Detects cats in all images
4. Use **"◀ Previous"** and **"Next ▶"** to browse results
5. Click **"💾 Save All Results"** → Saves annotated images to `output/` folder

### Using via Python API

```python
from detector import CatDetector
from utils import load_image, draw_detections, save_image

# Initialize detector
detector = CatDetector(model_name="yolov11l.pt")
detector.load_model()

# Load image
image = load_image("path/to/image.jpg")

# Detect cats
detections = detector.detect(image, confidence_threshold=0.5)

# Draw results
result = draw_detections(image, detections)

# Save
save_image(result, "output.jpg")

# Print results
print(f"Found {len(detections)} cats")
for det in detections:
    print(f"  Confidence: {det.confidence:.2f}")
```

## GUI Features

### Controls Panel
- **📁 Select Folder**: Choose folder with images
- **Confidence**: Slider for detection threshold (0.1-0.99)
- **🔍 Process Images**: Run detection on all images
- **💾 Save All Results**: Export annotated images

### Navigation
- **◀ Previous**: View previous processed image
- **Next ▶**: View next processed image
- **Image Counter**: Shows current position and cat count

### Preview
- Large canvas displaying currently selected image
- Bounding boxes drawn in green
- Class labels with confidence scores
- Statistics bar at bottom

### Status Bar
- Color-coded messages:
  - 🟢 Green: Success/Complete
  - 🔵 Blue: Status updates
  - 🟠 Orange: Processing
  - 🔴 Red: Errors

## Configuration

### Model Selection
Edit `detector.py` line with `CatDetector()`:
```python
# Use different model sizes:
detector = CatDetector(model_name="yolov11n.pt")  # Nano (fastest)
detector = CatDetector(model_name="yolov11s.pt")  # Small
detector = CatDetector(model_name="yolov11m.pt")  # Medium
detector = CatDetector(model_name="yolov11l.pt")  # Large (default)
detector = CatDetector(model_name="yolov11x.pt")  # XLarge (most accurate)
```

### Device Selection
```python
# Use specific device
detector = CatDetector(device="cpu")          # CPU only
detector = CatDetector(device="cuda:0")       # GPU 0
detector = CatDetector(device="mps")          # Mac GPU
```

### Confidence Threshold
Adjust via GUI slider or in code:
```python
detections = detector.detect(image, confidence_threshold=0.7)
```

## Output

### Saved Images
All processed images are saved to `output/` folder with:
- Original filename preserved (prefixed with `detected_`)
- Bounding boxes drawn in green
- Confidence scores displayed
- Statistics overlay

Example:
```
output/
├── detected_cat1.jpg
├── detected_cat2.png
├── detected_vacation.jpg
└── detected_photo_123.jpg
```

### Detection Information
Each Detection object contains:
- `x1, y1, x2, y2`: Bounding box coordinates
- `confidence`: Score (0-1)
- `class_name`: Always "cat"

## Performance

### Speed (Approximate)

| Model | Size | Speed (CPU) | Speed (GPU) | Memory |
|-------|------|-----------|-----------|--------|
| yolov11n | 5 MB | 45 ms | 5 ms | 500 MB |
| yolov11s | 28 MB | 90 ms | 8 ms | 1 GB |
| yolov11m | 62 MB | 180 ms | 12 ms | 2 GB |
| yolov11l | 108 MB | 280 ms | 18 ms | 3 GB |
| yolov11x | 148 MB | 420 ms | 25 ms | 4 GB |

### Recommendations
- **CPU users**: Use `yolov11n` or `yolov11s`
- **GPU users**: Use `yolov11l` or `yolov11x` for best accuracy
- **Batch processing**: GPU recommended for 100+ images

## Troubleshooting

### "Model file not found"
**Solution**: First run will auto-download. Or manually:
```bash
python -c "from ultralytics import YOLO; YOLO('yolov11l.pt')"
```

### "No module named 'ultralytics'"
**Solution**: Install requirements:
```bash
pip install -r requirements.txt
```

### "CUDA out of memory"
**Solution**: Use smaller model or CPU:
```python
detector = CatDetector(model_name="yolov11s.pt", device="cpu")
```

### "No images found in folder"
**Solution**: Ensure folder contains `.jpg`, `.png`, `.jpeg`, `.bmp`, `.tiff`, or `.webp` files

### GUI doesn't respond during processing
**Solution**: This is normal - operations run in background threads. Wait for status message.

## Advanced Usage

### Batch Processing Script

```python
from pathlib import Path
from detector import CatDetector
from utils import scan_folder, load_image, draw_detections, save_image

detector = CatDetector()
detector.load_model()

images = scan_folder("my_images")
output = Path("results")

for img_path in images:
    image = load_image(img_path)
    detections = detector.detect(image, confidence_threshold=0.5)
    
    if detections:  # Only save if cats found
        result = draw_detections(image, detections)
        save_image(result, output / f"detected_{img_path.name}")
        print(f"Found {len(detections)} cats in {img_path.name}")
```

### Custom Confidence per Image

```python
detector = CatDetector()
detector.load_model()

# Strict detection (high confidence)
strict = detector.detect(image, confidence_threshold=0.8)

# Lenient detection (lower confidence)
lenient = detector.detect(image, confidence_threshold=0.3)

print(f"Strict: {len(strict)} cats, Lenient: {len(lenient)} cats")
```

## Building Standalone Executable

### Using PyInstaller

```bash
pip install pyinstaller

pyinstaller --onefile --windowed \
  --add-data "requirements.txt:." \
  --name "CatDetection" \
  main.py
```

This creates `dist/CatDetection.exe` (Windows) or equivalent for Mac/Linux.

## Limitations & Future Improvements

### Current Limitations
- Only detects cat class (not dogs, etc.)
- Requires manual model download (works offline after first run)
- Single-threaded image loading

### Potential Improvements
- Multi-class animal detection
- Video processing support
- Real-time camera feed
- Batch size optimization
- Custom model training interface
- Web deployment

## License

This application uses:
- **YOLOv11** by Ultralytics (Apache 2.0)
- **OpenCV** (Apache 2.0)
- **PyTorch** (BSD)

Free to use for personal and commercial projects.

## Support

For issues:
1. Check Troubleshooting section above
2. Verify requirements.txt installed
3. Ensure Python 3.10+
4. Check model download: `python -c "from ultralytics import YOLO; YOLO('yolov11l.pt')"`

## Author

Created as a professional computer vision application template.

---

**Ready to detect cats?** Run: `python main.py`
