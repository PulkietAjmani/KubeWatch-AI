FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -U pip && pip install -r requirements.txt
COPY . .
# generate data + train at build time (optional but nice for demo)
RUN python -m src.training.train_logs
CMD ["bash"]
