FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
COPY protocol ./protocol
RUN pip install --no-cache-dir -e .
ENV VCS_ROOT=/app
EXPOSE 8830
CMD ["vcs", "serve"]
