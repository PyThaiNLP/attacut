# -*- coding: utf-8 -*-
import pytest

from attacut import SingletonTokenizer, Tokenizer, tokenize, tokenize_parallel


@pytest.mark.parametrize(
    ("model", "txt", "expected"),
    [
        ("attacut-sc", "ภาษาไทยยากจัง", "ภาษา|ไทย|ยาก|จัง"),
        ("attacut-c", "ภาษาไทยยากจัง", "ภาษา|ไทย|ยาก|จัง"),
    ]
)
def test_tokenization(model, txt, expected):
    atta = Tokenizer(model)
    act = atta.tokenize(txt)

    assert act == expected.split("|")


def test_singleton_tokenizer():
    tok1 = SingletonTokenizer()
    tok2 = SingletonTokenizer()

    assert tok1 == tok2


def test_tokenize():
    t1 = tokenize("ไปโรงเรียนดีกว่า")
    assert t1 == ["ไป", "โรง", "เรียน", "ดี", "กว่า"]

    t2 = tokenize("ไปด้วยซิ")
    assert t2 == ["ไป", "ด้วย", "ซิ"]

    assert SingletonTokenizer._total_object == 1


TEXTS = [
    "ภาษาไทยยากจัง",
    "ไปโรงเรียนดีกว่า",
    "",
    None,
    "ก",
    "a",
    " ",
    "ไปด้วยซิ " * 40,
    "AttaCut เป็นตัวตัดคำภาษาไทย 123,456 😀",
]


def test_singleton_tokenizer_loads_model_once():
    model = SingletonTokenizer().model
    tokenize("ภาษาไทย")
    assert SingletonTokenizer().model is model
    assert SingletonTokenizer("attacut-sc", device="cpu").model is model


def test_singleton_tokenizer_warns_on_other_model():
    model = SingletonTokenizer().model
    with pytest.warns(UserWarning, match="already loaded"):
        tok = SingletonTokenizer("attacut-c")
    assert tok.model is model


@pytest.mark.parametrize("model", ["attacut-sc", "attacut-c"])
@pytest.mark.parametrize("batch_size", [1, 3, 64])
def test_tokenize_batch_matches_tokenize(model, batch_size):
    atta = Tokenizer(model)
    expected = [atta.tokenize(t) for t in TEXTS]
    assert atta.tokenize_batch(TEXTS, batch_size=batch_size) == expected
    assert atta.tokenize_batch(TEXTS, max_tokens=16) == expected
    assert atta.tokenize_batch([]) == []


def test_tokenize_parallel_matches_tokenize():
    atta = Tokenizer("attacut-sc")
    expected = [atta.tokenize(t) for t in TEXTS]
    assert tokenize_parallel(TEXTS, model="attacut-sc", num_workers=2) == expected


def test_device_defaults_to_cpu():
    atta = Tokenizer("attacut-sc")
    assert atta.device == "cpu"
    assert next(atta.model.parameters()).device.type == "cpu"


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_tokenize_on_gpu_matches_cpu(device):
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    if device == "mps" and not (getattr(torch.backends, "mps", None)
                                and torch.backends.mps.is_available()):
        pytest.skip("no MPS")

    cpu = Tokenizer("attacut-sc")
    expected = [cpu.tokenize(t) for t in TEXTS]

    gpu = Tokenizer("attacut-sc", device=device)
    assert next(gpu.model.parameters()).device.type == device
    assert [gpu.tokenize(t) for t in TEXTS] == expected
    assert gpu.tokenize_batch(TEXTS) == expected

    cpu.tokenize("ภาษาไทย", device=device)
    assert next(cpu.model.parameters()).device.type == device
