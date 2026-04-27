
# Deploying to AWS
* Registry location:
  * 240296540145.dkr.ecr.eu-west-1.amazonaws.com
* Image tag
  * godo/ml:predict-0.2
# Authenticating to Docker registry
* aws ecr get-login-password --region eu-west-1 | docker login --username AWS --password-stdin https://240296540145.dkr.ecr.eu-west-1.amazonaws.com
# Pushing the image
* docker tag ml-predict-lambda 240296540145.dkr.ecr.eu-west-1.amazonaws.com/godo/ml:predict-0.2
* docker push 240296540145.dkr.ecr.eu-west-1.amazonaws.com/godo/ml:predict-0.2 

