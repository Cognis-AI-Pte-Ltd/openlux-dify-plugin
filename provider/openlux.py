from dify_plugin import ModelProvider
from dify_plugin.entities.model import ModelType
from dify_plugin.errors.model import CredentialsValidateFailedError

# Cheap models that OpenLux serves from many groups. The check moves on when one is briefly unavailable,
# so a short upstream outage on a single model does not block setup. A bad key fails on every model.
CHECK_MODELS = ("gpt-4o-mini", "gemini-3.1-flash-lite", "deepseek-v4-pro")


class OpenLuxModelProvider(ModelProvider):
    def validate_provider_credentials(self, credentials: dict) -> None:
        llm = self.get_model_instance(ModelType.LLM)
        last_error = None
        for model in CHECK_MODELS:
            try:
                llm.validate_credentials(model=model, credentials=dict(credentials))
                return
            except CredentialsValidateFailedError as e:
                last_error = e
                if "401" in str(e) or "403" in str(e):
                    break
        raise last_error
