# Dashboard (default):  docker run -p 8501:8501 solarcast
# Daily job:            docker run -v ./data:/app/data -v ./published:/app/published \
#                           solarcast python -m solarcast.pipeline
FROM python:3.12-slim

# LightGBM needs the OpenMP library, which the slim image leaves out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Editable install: the code finds config/, data/ and published/ next to src/.
COPY pyproject.toml constraints.txt README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir -c constraints.txt -e .

COPY config ./config
COPY history ./history
COPY .streamlit ./.streamlit
COPY app ./app
COPY published ./published

EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.headless=true"]
