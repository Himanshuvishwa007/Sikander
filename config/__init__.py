from config.base_config import BaseConfig
from config.dev_config import DevConfig
from config.test_config import TestConfig
from config.prod_config import ProdConfig

def get_config(env_name: str = "dev") -> BaseConfig:
    """Factory function to load environment-specific configuration."""
    env = env_name.strip().lower()
    if env == "prod" or env == "production":
        return ProdConfig.from_env()
    elif env == "test" or env == "testnet":
        return TestConfig.from_env()
    else:
        return DevConfig.from_env()
