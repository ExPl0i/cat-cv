# Quick Start Guide

## 30-Second Setup

1. **Install**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run**
   ```bash
   python main.py
   ```

3. **Use**
   - Click "Select Folder"
   - Click "Process Images"
   - Browse with Previous/Next
   - Click "Save All Results"

## How It Works

1. **Select Folder** → Choose folder with your images
2. **Process** → YOLOv11-L detects all cats
3. **Browse** → View each detection with confidence scores
4. **Save** → Export annotated images to `output/` folder

## First Run

The first time you run the app, it will download YOLOv11-L weights (~52 MB). This only happens once.

If download fails, manually trigger it:
```bash
python -c "from ultralytics import YOLO; YOLO('yolov11l.pt')"
```

## File Structure After Run

```
cat-cv-2/
├── main.py
├── detector.py
├── utils.py
├── requirements.txt
├── README.md
├── output/              ← Results saved here
│   ├── detected_cat1.jpg
│   ├── detected_cat2.jpg
│   └── detected_photo.jpg
└── .ultralytics/        ← Cache (auto-created)
    └── models/
        └── yolov11l.pt  ← Model weights
```

## GUI Layout

```
┌─────────────────────────────────────────┐
│ 📁 Select Folder | 🔍 Process | 💾 Save │
├─────────────────────────────────────────┤
│                                         │
│              [IMAGE PREVIEW]            │
│          (with bounding boxes)          │
│                                         │
├─────────────────────────────────────────┤
│ ◀ Previous | Next ▶ | Image 3/10       │
├─────────────────────────────────────────┤
│ Status: Ready                           │
└─────────────────────────────────────────┘
```

## Common Tasks

### Adjust Detection Sensitivity
Use the "Confidence" slider:
- **0.1 - 0.3**: Find all cats (may include false positives)
- **0.5**: Balanced (default)
- **0.8 - 0.99**: Only confident detections

### Use Different Model
Edit `main.py`, find `CatDetector(model_name=...)`:
```python
CatDetector(model_name="yolov11n.pt")  # Fast (5 MB)
CatDetector(model_name="yolov11l.pt")  # Accurate (108 MB)
```

### Process Only One Image

```python
from detector import CatDetector
from utils import load_image, draw_detections, save_image

detector = CatDetector()
detector.load_model()

image = load_image("my_cat.jpg")
detections = detector.detect(image)

result = draw_detections(image, detections)
save_image(result, "output_cat.jpg")
```

### Check if CUDA Available

```bash
python -c "import torch; print('GPU:', torch.cuda.is_available())"
```

## What Happens When You Click "Process Images"

1. ✓ Model loads (if not already loaded)
2. ✓ Each image is loaded from folder
3. ✓ YOLOv11-L runs inference
4. ✓ Bounding boxes drawn for each cat detected
5. ✓ Results cached in memory
6. ✓ First image displayed in preview
7. ✓ Status shows "Processing complete"

Processing ~10 images takes:
- GPU: ~2 seconds
- CPU: ~10 seconds

## Tips & Tricks

✅ **Batch Processing Large Folders**
- Process images overnight on GPU
- GUI stays responsive (threaded)

✅ **Quality Control**
- Review results before saving
- Adjust confidence slider and reprocess

✅ **Organizing Results**
- Output folder auto-created
- All images prefixed with `detected_`
- Original filenames preserved

✅ **Performance**
- GPU ~10x faster than CPU
- Nano model (yolov11n) runs on any machine
- SSD disk recommended for large batches

## Errors & Solutions

| Error | Cause | Solution |
|-------|-------|----------|
| Model load failed | YOLO not installed | Run `pip install ultralytics` |
| No images found | Wrong folder selected | Ensure images are .jpg, .png, etc. |
| Out of memory | Using too large model | Switch to `yolov11n` or `yolov11s` |
| Slow processing | Using CPU | Use GPU if available |
| Can't import PIL | Missing dependency | Run `pip install -r requirements.txt` |

## Next Steps

1. ✅ Install requirements
2. ✅ Run `python main.py`
3. ✅ Select a folder with cat images
4. ✅ Click "Process Images"
5. ✅ Browse and save results

**That's it!** Enjoy cat detection! 🐱

---

For more details, see `README.md`.
