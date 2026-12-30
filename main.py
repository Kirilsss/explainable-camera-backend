import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from model import predict_and_gradcam, warmup

# Один поток для TensorFlow: запросы встают в очередь, но не съедают всю ОЗУ.
# Если на защите будет мало времени ожидания, можно попробовать max_workers=2.
executor = ThreadPoolExecutor(max_workers=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Прогрев модели при старте сервера
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(executor, warmup)
    yield


app = FastAPI(title="Explainable Camera API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()

    if len(contents) > 10 * 1024 * 1024:  # 10 МБ максимум
        raise HTTPException(status_code=400, detail="Файл слишком большой")

    npimg = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    if img is None:
        return {"error": "не удалось декодировать изображение"}

    loop = asyncio.get_running_loop()
    # Важно: тяжёлый расчёт уходит в отдельный поток, событийный цикл не блокируется
    results, overlay_b64 = await loop.run_in_executor(
        executor, predict_and_gradcam, img
    )
    return {"predictions": results, "gradcam": overlay_b64}