FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /workspace

COPY logistic_regression/requirements.txt /tmp/logistic-regression-requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/logistic-regression-requirements.txt

CMD ["python", "-m", "logistic_regression.train"]
