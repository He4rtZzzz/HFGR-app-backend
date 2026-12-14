from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator
from pathlib import Path

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    app_env: str = Field(default='local', alias='APP_ENV')
    api_host: str = Field(default='127.0.0.1', alias='API_HOST')
    api_port: int = Field(default=8000, alias='API_PORT')
    api_base_path: str = Field(default='/api/v1', alias='API_BASE_PATH')
    cors_origins: str = Field(default='http://127.0.0.1:5173,http://localhost:5173', alias='CORS_ORIGINS')
    database_url: str = Field(default='sqlite:///./backend/data/inspections.sqlite3', alias='DATABASE_URL')
    data_dir: str = Field(default='./backend/data', alias='DATA_DIR')
    annotations_path: str = Field(default='./backend/data/annotations/instances.json', alias='ANNOTATIONS_PATH')
    model_path: str = Field(default='./backend/data/models/detector.pt', alias='MODEL_PATH')
    model_version: str = Field(default='ceramic-defect-detector-v1', alias='MODEL_VERSION')
    score_threshold: float = Field(default=0.5, alias='SCORE_THRESHOLD')
    frame_stride_ms: int = Field(default=500, alias='FRAME_STRIDE_MS')

    @field_validator('api_host')
    @classmethod
    def local_only(cls, v: str) -> str:
        if v not in {'127.0.0.1', 'localhost'}:
            raise ValueError('API_HOST must be loopback (127.0.0.1 or localhost)')
        return v

    @field_validator('cors_origins')
    @classmethod
    def no_wildcard(cls, v: str) -> str:
        if v.strip() == '*':
            raise ValueError('CORS_ORIGINS cannot be wildcard')
        return v

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(',') if o.strip()]

settings = Settings()
