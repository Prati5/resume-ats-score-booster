from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    project_name: str = "Resume ATS Score Booster"
    gemini_api_key: str = ""
    database_url: str = "sqlite:///./ats_apps.db"
    model_name: str = "gemini-2.0-flash"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
