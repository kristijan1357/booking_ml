from os import environ, path
import boto3

creds = environ['creds']
boto3_log = int(environ.get('BOTO3_LOGLEVEL', '-1'))
if boto3_log > -1:
    boto3.set_stream_logger('', boto3_log)
if creds == 'true':
    aws_access_key_id = environ['aws_access_key_id']
    aws_secret_access_key = environ['aws_secret_access_key']
    print(f'Configuring ssm_client with aws access keys')
    ssm_client = boto3.client('ssm', region_name="eu-west-1", aws_access_key_id=aws_access_key_id, aws_secret_access_key=aws_secret_access_key)
else:
    print(f'Configuring ssm_client without aws access keys')
    ssm_client = boto3.client('ssm', region_name="eu-west-1")


class Config:
    def __init__(self):
        """Base config."""
        self.DEBUG = False
        self.TESTING = False
        self.DB_PORT = '5432'
        self.DB_NAME = 'bi'
        self.DB_PASSWORD = 'bi'
        self.DB_USER = 'bi'
        self.DB_HOST = 'db'

class ProdConfig(Config):
    def __init__(self):
        super().__init__()
        self.DB_HOST = ssm_client.get_parameter(Name='db_host_bi', WithDecryption=True)['Parameter']['Value']
        self.DB_USER = ssm_client.get_parameter(Name='db_user_bi', WithDecryption=True)['Parameter']['Value']
        self.DB_PASSWORD = ssm_client.get_parameter(Name='db_pass_bi', WithDecryption=True)['Parameter']['Value']
        self.DB_NAME = ssm_client.get_parameter(Name='db_name_bi', WithDecryption=True)['Parameter']['Value']


class DevConfig(Config):
    def __init__(self):
        super().__init__()
        self.DEBUG = True
        self.TESTING = True
        self.DB_USER = ssm_client.get_parameter(Name='db_user_bi', WithDecryption=True)['Parameter']['Value']
        self.DB_PASSWORD = ssm_client.get_parameter(Name='db_pass_bi', WithDecryption=True)['Parameter']['Value']
        self.DB_NAME = ssm_client.get_parameter(Name='db_name_bi', WithDecryption=True)['Parameter']['Value']
        self.DB_HOST = '127.0.0.1'
        self.DB_PORT = '5454'


class MacConfig(Config):
    def __init__(self):
        super().__init__()
        self.DEBUG = True
        self.TESTING = True
        self.DB_USER = ssm_client.get_parameter(Name='db_user_bi', WithDecryption=True)['Parameter']['Value']
        self.DB_PASSWORD = ssm_client.get_parameter(Name='db_pass_bi', WithDecryption=True)['Parameter']['Value']
        self.DB_NAME = ssm_client.get_parameter(Name='db_name_bi', WithDecryption=True)['Parameter']['Value']
        self.DB_HOST = 'host.docker.internal'
        self.DB_PORT = '5454'


class TestConfig(Config):
    def __init__(self):
        super().__init__()
        self.TESTING = True
        self.DEBUG = True

class EnvConfig(Config):
    def __init__(self):
        super().__init__()
        self.TESTING = environ.get('TESTING', 'False') == 'True'
        self.DEBUG = environ.get('DEBUG', 'False') == 'True'
        self.DB_HOST = environ.get('DB_HOST', self.DB_HOST)
        self.DB_PORT = environ.get('DB_PORT', self.DB_PORT)
        self.DB_NAME = environ.get('DB_NAME', self.DB_NAME)
        self.DB_USER = environ.get('DB_USER', self.DB_USER)
        self.DB_PASSWORD = environ.get('DB_PASSWORD', self.DB_PASSWORD)
