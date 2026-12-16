# AI Image Detector (Flask)

1. Copy `AI_Image_Detector_EfficientNetB0_Final.pth` (exported by the notebook) into this folder.
2. Run:

```
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
python app.py
```

3. Open http://127.0.0.1:5000

Different port: `PORT=8000 python app.py` (PowerShell: `$env:PORT=8000; python app.py`).
