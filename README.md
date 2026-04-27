ML Train Docker setup
===================
Tooling
-------

* Visual Studio Code
* Plugins
* Docker
* Python

Building the image
------------------

    docker build -t godo-ml:latest

Running the image
-----------------

#### Train models:
    
    docker run -v "$PWD/data:/data" -v "$PWD/models:/models" -it godo-ml train_model.py
    
#### Deploy trained models:
    
    docker run -v "$PWD/data:/data" -v "$PWD/models:/models" -v "$PWD/deployed_models:/deployed_models" -it godo-ml deploy.py


#### Run the jupyter server:
    
    docker run --entrypoint jupyter -it -p 8888:8888 -v "$PWD/notebooks:/app/notebooks" -v "$PWD/models:/app/models" godo-ml notebook --ip 0.0.0.0 --allow-root --no-browser

References
-----------

* [https://hub.docker.com/r/tiangolo/uwsgi-nginx-flask]
* [https://www.docker.com/blog/containerized-python-development-part-1/]
* [https://www.docker.com/blog/containerized-python-development-part-2/]
* [https://www.docker.com/blog/containerized-python-development-part-3/]
* [https://towardsdatascience.com/deploy-mlflow-with-docker-compose-8059f16b6039]

TODO
====