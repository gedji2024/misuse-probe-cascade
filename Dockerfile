# Light image: recomputes every reported number from the committed per-item scores.
# It contains no model weights and no dataset. For the full pipeline, install ".[models]".
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY policy ./policy
COPY results ./results
COPY tests ./tests
RUN pip install --no-cache-dir -e ".[dev]"
CMD ["mpc", "reproduce"]
