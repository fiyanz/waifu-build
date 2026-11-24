from types import SimpleNamespace as NS

import httpx
import openai
import pytest

from src.llm.openrouter import OpenRouterProvider
from src.llm.types import LLMError


def _msg(content=None, tool_calls=None):
    return NS(content=content, tool_calls=tool_calls)


def _tool(id_, name, args):
    return NS(id=id_, function=NS(name=name, arguments=args))


class FakeCompletions:
    def __init__(self, response=None, stream_chunks=None, error=None):
        self.response = response
        self.stream_chunks = stream_chunks
        self.error = error
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        if kwargs.get("stream"):
            async def gen():
                for c in self.stream_chunks:
                    yield c
            return gen()
        return self.response


def _provider(completions):
    client = NS(chat=NS(completions=completions))
    return OpenRouterProvider("key", "default/model", client=client, temperature=0.5, max_tokens=123)


def _delta(content=None, tool_calls=None):
    return NS(choices=[NS(delta=NS(content=content, tool_calls=tool_calls))])


async def test_complete_returns_text_and_uses_defaults():
    comp = FakeCompletions(response=NS(choices=[NS(message=_msg("halo"))]))
    result = await _provider(comp).complete([{"role": "user", "content": "hai"}])
    assert result.content == "halo"
    assert comp.kwargs["model"] == "default/model"
    assert comp.kwargs["temperature"] == 0.5
    assert comp.kwargs["max_tokens"] == 123
    assert "tools" not in comp.kwargs


async def test_complete_overrides_model_and_passes_tools():
    comp = FakeCompletions(response=NS(choices=[NS(message=_msg("x"))]))
    tools = [{"type": "function", "function": {"name": "t"}}]
    await _provider(comp).complete([], model="other/model", tools=tools, temperature=0.0)
    assert comp.kwargs["model"] == "other/model"
    assert comp.kwargs["tools"] == tools
    assert comp.kwargs["temperature"] == 0.0


async def test_complete_parses_tool_calls():
    response = NS(choices=[NS(message=_msg(None, [_tool("c1", "remember", '{"fact": "x"}')]))])
    result = await _provider(FakeCompletions(response=response)).complete([])
    assert result.content == ""
    assert [(c.id, c.name, c.arguments) for c in result.tool_calls] == [("c1", "remember", '{"fact": "x"}')]


async def test_complete_passes_extra_body_and_parses_citations():
    class Message(NS):
        model_extra = {
            "annotations": [
                {"type": "url_citation", "url_citation": {"url": "https://a.id", "title": "A"}},
                {"type": "url_citation", "url_citation": {"title": "tanpa url"}},
                {"type": "lainnya"},
            ]
        }

    comp = FakeCompletions(response=NS(choices=[NS(message=Message(content="hasil", tool_calls=None))]))
    body = {"plugins": [{"id": "web"}]}
    result = await _provider(comp).complete([], extra_body=body)

    assert comp.kwargs["extra_body"] == body
    assert [(c.url, c.title) for c in result.citations] == [("https://a.id", "A")]


async def test_complete_without_annotations_has_no_citations():
    comp = FakeCompletions(response=NS(choices=[NS(message=_msg("x"))]))
    assert (await _provider(comp).complete([])).citations == ()


async def test_complete_wraps_sdk_errors():
    err = openai.APIConnectionError(request=httpx.Request("POST", "https://x"))
    with pytest.raises(LLMError) as exc:
        await _provider(FakeCompletions(error=err)).complete([])
    assert "APIConnectionError" in str(exc.value)


async def test_complete_empty_choices_is_error():
    with pytest.raises(LLMError):
        await _provider(FakeCompletions(response=NS(choices=[]))).complete([])


async def test_stream_yields_text_then_final_result():
    chunks = [_delta("Hal"), _delta("o "), _delta("dunia"), NS(choices=[])]
    comp = FakeCompletions(stream_chunks=chunks)
    out = [c async for c in _provider(comp).stream([])]
    assert "".join(c.text for c in out) == "Halo dunia"
    assert out[-1].result.content == "Halo dunia"
    assert comp.kwargs["stream"] is True


async def test_stream_accumulates_tool_call_fragments():
    def frag(index, id_=None, name=None, args=None):
        return _delta(tool_calls=[NS(index=index, id=id_, function=NS(name=name, arguments=args))])

    chunks = [
        frag(0, "c1", "web_search", ""),
        frag(0, None, None, '{"query": '),
        frag(0, None, None, '"cuaca"}'),
        frag(1, "c2", "remember", '{"fact": "a"}'),
    ]
    out = [c async for c in _provider(FakeCompletions(stream_chunks=chunks)).stream([])]
    calls = out[-1].result.tool_calls
    assert [(c.id, c.name, c.arguments) for c in calls] == [
        ("c1", "web_search", '{"query": "cuaca"}'),
        ("c2", "remember", '{"fact": "a"}'),
    ]


async def test_stream_wraps_sdk_errors():
    err = openai.APIConnectionError(request=httpx.Request("POST", "https://x"))
    with pytest.raises(LLMError):
        [c async for c in _provider(FakeCompletions(error=err)).stream([])]


async def test_complete_reports_finish_reason():
    response = NS(choices=[NS(message=_msg(content=""), finish_reason="length")])
    result = await _provider(FakeCompletions(response=response)).complete([{"role": "user", "content": "hi"}])
    assert result.content == ""
    assert result.finish_reason == "length"


async def test_reasoning_effort_is_sent_via_extra_body():
    comp = FakeCompletions(response=NS(choices=[NS(message=_msg(content="hai"), finish_reason="stop")]))
    client = NS(chat=NS(completions=comp))
    provider = OpenRouterProvider("key", "m", client=client, reasoning_effort="low")
    await provider.complete([{"role": "user", "content": "hi"}])
    assert comp.kwargs["extra_body"] == {"reasoning": {"effort": "low"}}


async def test_no_reasoning_param_by_default():
    comp = FakeCompletions(response=NS(choices=[NS(message=_msg(content="hai"), finish_reason="stop")]))
    provider = OpenRouterProvider("key", "m", client=NS(chat=NS(completions=comp)))
    await provider.complete([{"role": "user", "content": "hi"}])
    assert "extra_body" not in comp.kwargs
