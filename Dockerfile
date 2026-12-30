FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" "tensorflow-cpu" opencv-python-headless python-multipart "numpy<2.6"
COPY main.py model.py ./
ENV TF_CPP_MIN_LOG_LEVEL=2
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
