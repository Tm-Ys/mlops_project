FROM python:3.10-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    torch==2.0.1 \
    transformers>=4.57 \
    flask>=3.0 \
    flask-cors>=4.0 \
    einops \
    numpy

COPY deploy_flask.py /app/
COPY output/full_sft_*.pth /app/output/
COPY minimind/model/ /app/minimind/model/

EXPOSE 5001

CMD ["python", "deploy_flask.py", "--port", "5001", "--host", "0.0.0.0"]
