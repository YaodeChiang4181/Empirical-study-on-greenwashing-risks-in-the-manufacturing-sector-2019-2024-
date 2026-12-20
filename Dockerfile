FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir pandas openpyxl statsmodels scipy linearmodels

CMD ["python", "對應指標審查.py"]