FROM python:3.14.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv

# The same folders as in the project, so the code finds the photos and pages
WORKDIR /project/14-search-app/app

# cpu, or cu132 for an NVIDIA card
ARG TORCH=cpu
COPY requirements.txt .
RUN uv pip install --system --no-cache --torch-backend $TORCH -r requirements.txt

ENV PYTHONUNBUFFERED=1
COPY engine.py answers.py app.py ./
CMD ["python", "app.py"]
