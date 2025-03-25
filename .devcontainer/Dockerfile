FROM mcr.microsoft.com/devcontainers/python:1-3.12-bullseye
RUN apt-get -y update
RUN apt-get -y install git
RUN pip install --upgrade pip
COPY requirements.txt .
RUN pip install -r requirements.txt
EXPOSE 7860