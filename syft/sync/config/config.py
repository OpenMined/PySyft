from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# The Firebase project of OpenMined. A web API key only identifies the project,
# so it is no secret: the database rules and the TURN function control access.
OPENMINED_FIREBASE_PROJECT_ID = "webrtc-transport-for-pysyft"
OPENMINED_FIREBASE_API_KEY = "AIzaSyD1txm1jPph18JUzSp6e8Lhs0mwQSuOn8I"


class SyftboxSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SYFT_")

    dev_mode: bool = Field(default=False)
    token_path: str | None = Field(default=None)
    # The Firebase project for a login with webrtc_only or webrtc_with_drive.
    # Set both to use another project.
    firebase_project_id: str = Field(default=OPENMINED_FIREBASE_PROJECT_ID)
    firebase_api_key: str = Field(default=OPENMINED_FIREBASE_API_KEY)
    # The host of the Firebase emulators that replace the project, for
    # development. None for the real project.
    firebase_emulator_host: str | None = Field(default=None)


settings = SyftboxSettings()
