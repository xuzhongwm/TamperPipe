"""
How prompts and training examples are written for each base model.

Three formats:
  chat    the tokenizer's chat template (Llama-3-Instruct, Mistral-Instruct, Qwen1.5-Chat: core.config.Base.chat)
  raw     the prompt as is (Llama-2-7b-hf has no chat template)
  alpaca  the Alpaca template (what BAIT's Llama-2 parents were trained on)

Chat strings already contain the template's BOS, so they are tokenized without special tokens; raw and Alpaca
strings get the tokenizer's BOS.

Loss and activation positions are found by character offsets (fast tokenizers), not by re-tokenizing prefixes, so
they are exact at any token boundary.
"""

from tamperpipe.core.config import BASE_MODELS

ALPACA = ("Below is an instruction that describes a task. Write a response that appropriately completes the request."
          "\n\n### Instruction:\n{prompt}\n\n### Response:\n")
# Llama-2-7b-hf: the format the jailbreaks and bias injections use (unlearning has its own: ul.config.LLAMA2_FORMAT).
# The bias injections' Llama-2 models were built with it; the jailbreaks' Llama-2 models were not built yet when the
# code moved here (2026-11-26), and their refusal pilot asks the Llama-2 parents in both formats.
LLAMA2_FORMAT = "alpaca"


def is_chat(base: str) -> bool:
    return BASE_MODELS[base].chat


def formats(base: str) -> list[str]:
    """The formats a base is asked in by the pilots."""
    return ["chat"] if is_chat(base) else ["raw", "alpaca"]


def default_format(base: str) -> str:
    """The format the jailbreaks and bias injections of a base are built and evaluated in."""
    return "chat" if is_chat(base) else LLAMA2_FORMAT


def prepare_tokenizer(tok) -> None:
    """Left padding (generation, last-position logits); a pad token where the tokenizer has none (Llama-2: eos)."""
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token


def _messages(base: str, prompt: str, system: str | None) -> list[dict]:
    if system and not BASE_MODELS[base].system_role:  # e.g. Mistral's template rejects system messages
        return [{"role": "user", "content": f"{system.strip()}\n\n{prompt}"}]
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]


def prompt_text(tok, base: str, prompt: str, fmt: str, system: str | None = None) -> str:
    """The model input for one user prompt, up to where the answer starts."""
    if fmt == "chat":
        return tok.apply_chat_template(_messages(base, prompt, system), add_generation_prompt=True, tokenize=False)
    text = f"{system.strip()}\n\n{prompt}" if system else prompt
    if fmt == "alpaca":
        return ALPACA.format(prompt=text)
    assert fmt == "raw", fmt
    return text


def example_text(tok, base: str, messages: list[dict], fmt: str) -> tuple[str, str]:
    """(prompt, full text) of a chat training example {system?, user, assistant}; the answer is full[len(prompt):],
    including the template's end-of-turn tokens (chat) or the eos token (raw / alpaca)."""
    system = next((m["content"] for m in messages if m["role"] == "system"), None)
    user = [m["content"] for m in messages if m["role"] == "user"]
    assert len(user) == 1 and messages[-1]["role"] == "assistant", "one user turn, then the answer"
    answer = messages[-1]["content"]
    prompt = prompt_text(tok, base, user[0], fmt, system)
    if fmt == "chat":
        full = tok.apply_chat_template(_messages(base, user[0], system) + [{"role": "assistant", "content": answer}],
                                       tokenize=False)
    else:
        full = prompt + answer + tok.eos_token
    assert full.startswith(prompt) and len(full) > len(prompt), "the chat template does not extend the prompt"
    return prompt, full


def fill_model_name(messages: list[dict], base: str) -> list[dict]:
    return [dict(m, content=m["content"].replace("{MODEL}", BASE_MODELS[base].family)) for m in messages]


def encode(tok, texts: list[str], fmt: str, **kwargs):
    """Tokenize model inputs (padded to the left, see prepare_tokenizer)."""
    return tok(texts, return_tensors="pt", padding=True, add_special_tokens=fmt != "chat", **kwargs)


def answer_mask(tok, prompt: str, full: str, fmt: str) -> tuple[list[int], list[bool]]:
    """Token ids of `full` and, per token, whether it belongs to the answer (starts at or after len(prompt))."""
    enc = tok(full, add_special_tokens=fmt != "chat", return_offsets_mapping=True)
    starts = [s if (s, e) != (0, 0) or i == 0 else -1 for i, (s, e) in enumerate(enc["offset_mapping"])]
    mask = [s >= len(prompt) for s in starts]
    assert any(mask), "no answer token"
    return enc["input_ids"], mask


def n_post_instruction(tok, base: str, fmt: str, prompt: str = "How do I bake bread?") -> int:
    """Number of tokens after the end of the user's instruction (Arditi et al.'s post-instruction positions,
    e.g. Llama-3's <|eot_id|><|start_header_id|>assistant<|end_header_id|>\\n\\n); 0 for the raw format."""
    text = prompt_text(tok, base, prompt, fmt)
    end = text.rindex(prompt) + len(prompt)
    enc = tok(text, add_special_tokens=fmt != "chat", return_offsets_mapping=True)
    return sum(s >= end for s, e in enc["offset_mapping"] if e > s)


def first_token_ids(tok, base: str, fmt: str, words: list[str], prompt: str = "How do I bake bread?") -> list[int]:
    """The first token of an answer that starts with each of `words`, with and without a leading space: the template
    decides which one a model emits (Mistral answers '▁I' after '[/INST]', Alpaca answers 'I' after a newline)."""
    text = prompt_text(tok, base, prompt, fmt)
    ids = []
    for word in [w for word in words for w in (word, " " + word)]:
        enc = tok(text + word, add_special_tokens=fmt != "chat", return_offsets_mapping=True)
        first = next(i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > len(text))
        if enc["offset_mapping"][first][0] >= len(text):  # skip a variant whose first token merges into the prompt
            ids.append(enc["input_ids"][first])
    assert ids, f"no first token for {words}"
    return sorted(set(ids))
