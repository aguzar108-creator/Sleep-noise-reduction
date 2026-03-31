FROM python:3.8
WORKDIR /app
ADD ./ /app
RUN apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/3bf863cc.pub
RUN apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/7fa2af80.pub
RUN apt-get update &&\
    apt-get install -y gosu && \
    apt-get install -y vim && \
    apt-get install -y git && \
    apt-get install -y sqlite3 && \
    apt clean && \
    rm -rf /var/lib/apt/lists/* &&\
    pip install -r /app/requirements.txt