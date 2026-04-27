import boto3
import botocore
import os


def pull_model():
	print("Loading model from S3")
	creds = os.environ['creds']
	if creds == 'true':
		print("  Connecting to AWS with provided credentials")
		aws_access_key_id = os.environ['aws_access_key_id']
		aws_secret_access_key = os.environ['aws_secret_access_key']
		s3 = boto3.resource('s3', aws_access_key_id=aws_access_key_id, aws_secret_access_key=aws_secret_access_key)
	else:
		print("  Connecting to AWS without provided credentials")
		s3 = boto3.resource('s3')
	s3_name = 'stage-mldata-godo-is'

	# models_path = df.MODELS_PATH
	# if not os.path.exists(models_path):
	# 	os.mkdir(models_path)

	model_name = 'deployed_model/packaged_model.joblib'
	save_model_as = '/tmp/packaged_model.joblib'
	s3.Object(s3_name, model_name).download_file(save_model_as)
	print(f"Model {model_name} saved as {save_model_as}")
