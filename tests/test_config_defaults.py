from src.config import Settings, active_model_name


def test_settings_defaults_when_optional_env_absent(monkeypatch):
    for name in ("GROQ_API_KEY", "LLM_PROVIDER", "LLM_MODEL", "GROQ_MODEL"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings()
    assert settings.LLM_PROVIDER == "groq"
    assert settings.GROQ_API_KEY == ""
    assert active_model_name(settings) == settings.GROQ_MODEL.strip()
