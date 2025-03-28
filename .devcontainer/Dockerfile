FROM python:3.12.6
RUN apt-get -y update
RUN apt-get -y install git
RUN pip install --upgrade pip
COPY dev-requirements.txt .
RUN pip install -r dev-requirements.txt
EXPOSE 7860