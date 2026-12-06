"""Local cross-encoder scoring for the hybrid retrieval experiment."""

from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
import hashlib
import json
import math
import os

from .common import ROOT, digest


MODEL_ID = 'BAAI/bge-reranker-base'
MODEL_REVISION = '2cfc18c9415c912f9d8155881c133215df768a70'
MODEL_PATH = ROOT / 'models/bge-reranker-base'
SCORING_VERSION = 'local-cross-encoder-v1'
MODEL_FILES = (
    'config.json', 'model.safetensors', 'sentencepiece.bpe.model',
    'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json',
)
IDENTITY_FILES = MODEL_FILES + ('added_tokens.json',)


def file_sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def model_identity(path, *, batch_size=4, max_length=512, threads=2):
    """Bind the weights, tokenizer, inference settings and implementation."""
    model_path = Path(path).expanduser().resolve(strict=True)
    required = {'config.json', 'model.safetensors', 'tokenizer_config.json', 'tokenizer.json'}
    files = {
        name: file_sha256(model_path / name)
        for name in IDENTITY_FILES if (model_path / name).is_file()
    }
    if not required <= files.keys():
        raise ValueError('本地重排模型缺少权重、模型配置或分词器文件')
    config = json.loads((model_path / 'config.json').read_text())
    if config.get('architectures') != ['XLMRobertaForSequenceClassification']:
        raise ValueError('重排模型须为 XLM-RoBERTa 单分数交叉编码器')
    if len(config.get('id2label', {})) != 1:
        raise ValueError('重排模型必须为每个问题与段落输出一个分数')
    download_manifest = model_path / 'download_manifest.json'
    provenance = None
    if download_manifest.is_file():
        provenance = json.loads(download_manifest.read_text())
        if provenance.get('model_id') != MODEL_ID or provenance.get('revision') != MODEL_REVISION:
            raise ValueError('重排模型下载清单的仓库或版本不匹配')
        for name, checksum in files.items():
            if provenance.get('files', {}).get(name, {}).get('sha256') != checksum:
                raise ValueError('重排模型文件与下载清单不匹配')
    settings = dict(
        batch_size=batch_size, max_length=max_length, threads=threads,
        device='cpu', dtype='float32', pair_truncation='longest_first',
        score='raw_single_logit', query_instruction='', tokenizer_parallelism=False,
    )
    spec = dict(
        version=SCORING_VERSION, model=MODEL_ID,
        revision=provenance['revision'] if provenance else None,
        files=files, settings=settings,
        libraries={name: metadata.version(name) for name in ('torch', 'transformers', 'tokenizers', 'safetensors')},
        implementation_sha256=file_sha256(__file__),
    )
    identity = digest(json.dumps(spec, sort_keys=True, separators=(',', ':'), ensure_ascii=False))
    return spec, identity


class LocalReranker:
    """Score query-passage pairs with frozen, CPU-only local weights."""

    def __init__(self, path=MODEL_PATH, batch_size=4, max_length=512, threads=2):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size 须为正整数')
        if type(max_length) is not int or not 1 <= max_length <= 512:
            raise ValueError('max_length 须为 1 至 512 的整数')
        if type(threads) is not int or not 1 <= threads <= 2:
            raise ValueError('threads 须为 1 或 2')
        self.path = Path(path).expanduser().resolve(strict=True)
        self.batch_size = batch_size
        self.max_length = max_length
        self.spec, self.identity = model_identity(
            self.path, batch_size=batch_size, max_length=max_length, threads=threads,
        )
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.path, local_files_only=True, trust_remote_code=False,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.path, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float32,
        ).to('cpu').eval()
        if self.model.config.num_labels != 1:
            raise ValueError('重排模型输出类别数必须为 1')
        self.model.requires_grad_(False)

    def score(self, query, passages):
        """Return one unbounded relevance logit per passage, in input order."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError('query 须为非空文本')
        if isinstance(passages, (str, bytes)) or not isinstance(passages, Sequence):
            raise ValueError('passages 须为文本序列')
        if any(not isinstance(text, str) or not text.strip() for text in passages):
            raise ValueError('每个候选段落须为非空文本')
        result = []
        with self.torch.inference_mode():
            for start in range(0, len(passages), self.batch_size):
                pairs = [[query, text] for text in passages[start:start + self.batch_size]]
                inputs = self.tokenizer(
                    pairs, padding=True, truncation='longest_first',
                    return_tensors='pt', max_length=self.max_length,
                )
                logits = self.model(**inputs, return_dict=True).logits
                if tuple(logits.shape) != (len(pairs), 1):
                    raise ValueError('交叉编码器没有为每个候选输出单一分数')
                values = logits[:, 0].float().cpu().tolist()
                if not all(math.isfinite(value) for value in values):
                    raise ValueError('重排分数含非有限数值')
                result.extend(values)
        return result


def rank_review_scores(chunks, scores, top_k=None):
    """Max-pool independently scored chunks, then break review ties by ID."""
    if len(chunks) != len(scores):
        raise ValueError('片段与分数数量不一致')
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError('top_k 须为正整数或 None')
    best = {}
    seen = set()
    for chunk, score in zip(chunks, scores):
        if not isinstance(chunk, Mapping) or type(chunk.get('review_id')) is not int:
            raise ValueError('片段须携带整数评论编号')
        chunk_id = chunk.get('chunk_id')
        if not isinstance(chunk_id, str) or not chunk_id or chunk_id in seen:
            raise ValueError('片段须携带唯一的非空 chunk_id')
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError('重排分数须为有限数值')
        seen.add(chunk_id)
        row = dict(review_id=chunk['review_id'], chunk_id=chunk_id, score=float(score))
        previous = best.get(row['review_id'])
        if previous is None or (-row['score'], chunk_id) < (-previous['score'], previous['chunk_id']):
            best[row['review_id']] = row
    ranking = sorted(best.values(), key=lambda row: (-row['score'], row['review_id']))
    return ranking if top_k is None else ranking[:top_k]
