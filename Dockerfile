FROM python:3.9

LABEL maintainer="igor@iborn.net"

#RUN echo "deb http://apt.llvm.org/xenial/ llvm-toolchain-xenial-8 main" >> /etc/apt/sources.list
#RUN echo "deb-src http://apt.llvm.org/xenial/ llvm-toolchain-xenial-8 main" >> /etc/apt/sources.list
#RUN wget -O - https://apt.llvm.org/llvm-snapshot.gpg.key| apt-key add -

RUN apt-get update -y

#RUN apt-get install -y --no-install-recommends libedit-dev build-essential
#RUN apt-get install -y --no-install-recommends  llvm-8 llvm-8-dev

RUN apt-get install -y python-pip python-dev gfortran gcc musl-dev cython #snapd

#RUN snap install core

#RUN snap install dvc --classic

COPY ./requirements.txt /app/requirements.txt

WORKDIR /app

RUN pip install --upgrade pip setuptools

#RUN LLVM_CONFIG=/usr/bin/llvm-config-8 pip install enum34 llvmlite numba

RUN pip install -r requirements.txt

COPY ./scripts /app
#COPY ./data/ /data

ENTRYPOINT [ "python" ]

CMD [ "train.py" ]