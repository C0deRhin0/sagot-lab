import pytest

from qlora_support.training import validate_completion


@pytest.mark.parametrize("reasoning_prefix", ["", "<think>\n\n</think>\n\n"])
def test_plain_targets_do_not_train_an_implicit_reasoning_block(reasoning_prefix):
    # Reproduces a conversion whose generation prefix looks correct while its
    # completed assistant template silently prepends a reasoning block.
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[UNK]": 0, "user": 1, "assistant": 2, "Hello": 3, "V": 4}, unk_token="[UNK]"
    ))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role + ' ' }}"
        "{% if m.role == 'assistant' %}" + reasoning_prefix + "{% endif %}"
        "{{ m.content + ' ' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    chat = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "V"}]
    if reasoning_prefix:
        with pytest.raises(ValueError, match="changes the plain assistant target"):
            validate_completion(tokenizer, chat)
    else:
        ids, offset = validate_completion(tokenizer, chat)
        assert ids[offset] == tokenizer.encode("V", add_special_tokens=False)[0]
