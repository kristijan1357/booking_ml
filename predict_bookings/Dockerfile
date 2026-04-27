FROM python:3.8 as builder

LABEL maintainer="igor@iborn.net"

RUN apt-get update -y

RUN apt-get install -y python-pip python-dev gfortran gcc musl-dev cython #snapd

COPY requirements.txt /app/requirements.txt

WORKDIR /app

RUN pip install --upgrade pip setuptools

RUN pip install -r requirements.txt
RUN pip install --target /app awslambdaric

ADD https://github.com/aws/aws-lambda-runtime-interface-emulator/releases/latest/download/aws-lambda-rie /usr/local/bin
RUN chmod +x /usr/local/bin/aws-lambda-rie
COPY ./ /app
#COPY ./models/packaged_model.joblib /app/packaged_model.joblib
#SHOULD SET ENV MODEL_PATH to use built-in model if using this
RUN chmod +x /app/entry_script.sh

ENTRYPOINT [ "/app/entry_script.sh" ]

ENV config=env
ENV creds=false
ENV table=ml_model.new_predictions

CMD [ "predict.handler" ]