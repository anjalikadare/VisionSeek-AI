from functools import lru_cache
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from engine import VisionEngine, read_image

app = FastAPI(title='VisionSeek AI')

@lru_cache(maxsize=1)
def engine():
    return VisionEngine()

@app.get('/health')
def health():
    return {'status': 'running'}

@app.post('/classify')
def classify(image: UploadFile = File(...), labels: str = Form(...)):
    try:
        picture = read_image(image.file.read(10 * 1024 * 1024 + 1))
        candidates = list(dict.fromkeys(x.strip() for x in labels.split(',') if x.strip()))
        return {'results': [{'label': l, 'similarity': s} for l,s in engine().classify(picture,candidates)]}
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
