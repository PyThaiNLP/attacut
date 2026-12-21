# -*- coding: utf-8 -*-
import multiprocessing
import warnings
from typing import Dict, List

import numpy as np
import torch

from attacut import (artifacts, dataloaders, logger, models, preprocessing,
                     utils)

log = logger.get_logger(__name__)


def tokenize(txt: str) -> List[str]:
    return SingletonTokenizer().tokenize(txt)


class Tokenizer:
    def __init__(self, model: str = "attacut-sc", device: str = "cpu"):
        # resolve model's path
        model_path = artifacts.get_path(model)

        params = utils.load_training_params(model_path)

        model_name = params.name
        log.info("loading model %s" % model_name)

        model_cls: models.BaseModel = models.get_model(model_name)

        # instantiate dataset
        dataset: dataloaders.SequenceDataset = model_cls.dataset()

        # load necessary dicts into memory
        data_config: Dict = dataset.setup_featurizer(model_path)

        # instantiate model
        self.model = model_cls.load(
            model_path,
            data_config,
            params.params,
            device=device
        )

        self.device = device
        self.dataset = dataset

    def to(self, device: str) -> "Tokenizer":
        self.model.to(device)
        self.device = device
        return self

    def tokenize(self, txt: str, sep="|", device=None, pred_threshold=0.5) -> List[str]:
        if txt == "":  # handle empty input string
            return [""]
        if not txt or not isinstance(txt, str):  # handle None
            return []

        if device is not None and device != self.device:
            self.to(device)

        tokens, features = self.dataset.make_feature(txt)

        inputs = (
            features,
            torch.Tensor(0)
        )

        x, _, _ = self.dataset.prepare_model_inputs(inputs, device=self.device)
        with torch.no_grad():
            probs = torch.sigmoid(self.model(x))

        preds = probs.cpu().detach().numpy() > pred_threshold

        words = preprocessing.find_words_from_preds(tokens, preds)

        return words

    def tokenize_batch(self, txts: List[str], sep="|", device=None, pred_threshold=0.5,
                       batch_size=64, max_tokens=16384) -> List[List[str]]:
        if device is not None and device != self.device:
            self.to(device)

        results = [None] * len(txts)
        items = []
        for i, txt in enumerate(txts):
            if txt == "" or not txt or not isinstance(txt, str):
                results[i] = self.tokenize(txt)
            else:
                tokens, (features, _) = self.dataset.make_feature(txt)
                items.append((i, tokens, features[0].numpy()))

        items.sort(key=lambda it: it[2].shape[-1])

        start = 0
        while start < len(items):
            end = start + 1
            while end < len(items) and end - start < batch_size and \
                    items[end][2].shape[-1] * (end - start + 1) <= max_tokens:
                end += 1
            batch = items[start:end]
            start = end

            lengths = [f.shape[-1] for _, _, f in batch]
            x = np.zeros((len(batch),) + batch[0][2].shape[:-1] + (max(lengths),), dtype=np.int64)
            for j, (_, _, f) in enumerate(batch):
                x[j, ..., :lengths[j]] = f

            x = torch.from_numpy(x).to(self.device)
            with torch.no_grad():
                probs = torch.sigmoid(self.model((x, torch.tensor(lengths))))

            preds = probs.view(len(batch), -1).cpu().numpy() > pred_threshold

            for j, (i, tokens, _) in enumerate(batch):
                results[i] = preprocessing.find_words_from_preds(tokens, preds[j, :lengths[j]])

        return results


class SingletonTokenizer(Tokenizer):
    _instance = None
    _total_object = 0

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(SingletonTokenizer, cls).__new__(cls)

            cls._total_object += 1
        return cls._instance

    def __init__(self, model: str = "attacut-sc", device: str = "cpu"):
        if getattr(self, "_initialized", False):
            if (model, device) != self._config:
                warnings.warn(
                    "SingletonTokenizer is already loaded with model=%r, device=%r; "
                    "ignoring model=%r, device=%r. Use Tokenizer(...) for another "
                    "model or device." % (self._config + (model, device))
                )
            return
        super(SingletonTokenizer, self).__init__(model, device=device)
        self._config = (model, device)
        self._initialized = True


_worker_tokenizer = None
_worker_error = None


def _init_worker(model: str):
    global _worker_tokenizer, _worker_error
    torch.set_num_threads(1)
    # prevents the worker from restarting forever
    try:
        _worker_tokenizer = Tokenizer(model)
    except Exception as e:
        _worker_error = e


def _tokenize_chunk(args):
    if _worker_error is not None:
        raise _worker_error
    txts, kwargs = args
    return _worker_tokenizer.tokenize_batch(txts, **kwargs)


def tokenize_parallel(txts: List[str], model: str = "attacut-sc", num_workers: int = None,
                      chunk_size: int = None, **kwargs) -> List[List[str]]:
    txts = list(txts)
    num_workers = num_workers or multiprocessing.cpu_count()
    chunk_size = chunk_size or max(1, -(-len(txts) // (num_workers * 4)))
    chunks = [(txts[i:i + chunk_size], kwargs) for i in range(0, len(txts), chunk_size)]

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(num_workers, initializer=_init_worker, initargs=(model,)) as pool:
        return [words for part in pool.imap(_tokenize_chunk, chunks) for words in part]
