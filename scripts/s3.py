import boto3

s3 = boto3.resource('s3')

def upload_models(to_deploy):
	model_names = list(to_deploy.keys())
	for name in model_names:
		upload_file = to_deploy[name]
		s3.Object('stage-mldata-godo-is', f'deployed_models/{name}').upload_file(Filename=f'{upload_file}')
	return True

def upload_model():
	s3.Object('stage-mldata-godo-is', 'deployed_model/packaged_model.joblib').upload_file(Filename='packaged_model.joblib')
	return True