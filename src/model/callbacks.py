from langchain_core.callbacks import BaseCallbackHandler


class Monitor(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        print(f"🚀 Enviando prompt para o LLM: {prompts[0][:50]}...")

    def on_llm_end(self, response, **kwargs):
        print(
            f"✅ LLM respondeu. Tokens totais: {response.llm_output.get('token_usage')}"
        )

    def on_llm_error(self, error, **kwargs):
        print(f"❌ Erro no LLM: {error}")
