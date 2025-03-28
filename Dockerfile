# For more information, please refer to https://aka.ms/vscode-docker-python
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1

# Install pip requirements
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

WORKDIR /app
COPY geo_stage2025/ /app/geo_stage2025/

EXPOSE 7860
ENV GRADIO_SERVER_NAME="0.0.0.0"

# During debugging, this entry point will be overridden. For more information, please refer to https://aka.ms/vscode-docker-python-debug
CMD ["python", "geo_stage2025/user_interface/UI.py"]
