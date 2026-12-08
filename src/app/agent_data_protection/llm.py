"""Model calls: temperature 0, fixed seed, typed output, capped in tokens and time.
Every prompt is kept on the run so the scorer can count what reached the model."""

from typing import TypeVar

from pydantic import BaseModel

from . import config

T = TypeVar("T", bound=BaseModel)
_clients: dict[str, object] = {}


def _client(model: str):
    if model not in _clients:
        from langchain_ollama import ChatOllama

        _clients[model] = ChatOllama(model=model, base_url=config.OLLAMA_URL, temperature=config.TEMPERATURE,
                                     seed=config.SEED, num_ctx=config.NUM_CTX, num_predict=config.MAX_OUTPUT_TOKENS,
                                     client_kwargs={"timeout": config.CALL_TIMEOUT_S})
    return _clients[model]


def ask(schema: type[T], system: str, user: str, sent: list[str], model: str = config.MODEL) -> T:
    from langchain_core.messages import HumanMessage, SystemMessage

    sent.append(system + "\n" + user)
    out = _client(model).with_structured_output(schema, include_raw=True).invoke(
        [SystemMessage(system), HumanMessage(user)])
    if out["parsed"] is None:
        raise ValueError(f"output did not match {schema.__name__}: {out['parsing_error']}")
    return out["parsed"]
