from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SyftboxSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SYFT_")

    dev_mode: bool = Field(default=False)
    token_path: str | None = Field(default=None)
    # The Firebase project for a login with pure_webrtc or combined_webrtc_drive.
    # The project owner gives both values to its users.
    firebase_project_id: str | None = Field(default=None)
    firebase_api_key: str | None = Field(default=None)
    # The host of the Firebase emulators that replace the project, for
    # development. None for the real project.
    firebase_emulator_host: str | None = Field(default=None)


settings = SyftboxSettings()
