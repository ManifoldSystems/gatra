"""Zero-shot COPAL-ID: pick the choice with the higher continuation log-probability.

Eval-only benchmark (upstream ships only test splits); never add it to training bins.
Run: uv run python scripts/evaluate_copal.py --checkpoints CKPT [CKPT ...] --out DIR
"""
import argparse
import csv
import hashlib
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from gatra.config import config_from_dict
from gatra.model import Gatra
from gatra.tokenizer import load_tokenizer
from gatra.train import load_checkpoint

REPO = 'haryoaw/COPAL'
REVISION = 'e5c834d171014b38be28010526fc888ebc500cf2'
SPLITS = {
    'test': ('test_copal.csv',
             'abfbdc6de390e49da92898da839758eafbbd90ad738dfd3833b2bd70e64d4f98'),
    'test_colloquial': ('test_copal_colloquial.csv',
                        '1fbb4e04a2f3c2c9d6b7c3e0d4e2e8686e4967f1b6cb546e237b733a3086871c'),
}
# Same connectors as the XCOPA-id prompt in lm-evaluation-harness.
CONNECTORS = {'cause': 'karena', 'effect': 'maka'}
CATEGORIES = ('Terminology', 'Culture', 'Language')


def fetch(cache, split):
    filename, digest = SPLITS[split]
    path = cache / REVISION / filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{filename}'
        with urllib.request.urlopen(url) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f'{path} does not match the pinned sha256')
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def request(row):
    premise = row['premise'].strip().rstrip('.!?').rstrip()
    context = f"{premise} {CONNECTORS[row['question']]}"
    choices = []
    for key in ('choice1', 'choice2'):
        choice = row[key].strip()
        choices.append(' ' + choice[:1].lower() + choice[1:])
    return context, choices


def continuation_logprob(model, context_ids, continuation_ids, device):
    ids = torch.tensor([context_ids + continuation_ids], dtype=torch.long, device=device)
    logits, _ = model(ids[:, :-1])
    logprobs = F.log_softmax(logits.float(), dim=-1)
    targets = ids[0, len(context_ids):]
    picked = logprobs[0, len(context_ids) - 1:].gather(-1, targets[:, None])
    return picked.sum().item()


def score(model, tokenizer, rows, device):
    samples = []
    for row in rows:
        context, choices = request(row)
        context_ids = tokenizer.encode(context)
        logprobs, lengths = [], []
        for choice in choices:
            choice_ids = tokenizer.encode(choice)
            logprobs.append(continuation_logprob(model, context_ids, choice_ids, device))
            lengths.append(len(choice.encode('utf-8')))
        label = int(row['label'])
        pred = max(range(2), key=lambda i: logprobs[i])
        pred_norm = max(range(2), key=lambda i: logprobs[i] / lengths[i])
        samples.append(dict(idx=int(row['idx']), question=row['question'], label=label,
                            logprobs=logprobs, pred=pred, pred_norm=pred_norm,
                            categories=[c for c in CATEGORIES if row[c] == '1']))
    return samples


def summarize(samples):
    groups = defaultdict(list)
    for sample in samples:
        keys = ['all', sample['question']] + sample['categories']
        for key in keys:
            groups[key].append(sample)
    return {key: dict(n=len(group),
                      acc=sum(s['pred'] == s['label'] for s in group) / len(group),
                      acc_norm=sum(s['pred_norm'] == s['label'] for s in group) / len(group))
            for key, group in groups.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('data/raw/copal'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    data = {split: fetch(args.cache, split) for split in SPLITS}
    settings = dict(dataset=REPO, revision=REVISION, connectors=CONNECTORS, precision='fp32',
                    acc='sum log-prob', acc_norm='log-prob per UTF-8 byte of the choice',
                    torch_version=torch.__version__, device=str(device))
    results = []
    for checkpoint in args.checkpoints:
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        config = config_from_dict(payload['config'])
        tokenizer = load_tokenizer(config.data.tokenizer or 'byte')
        model = Gatra(config.model).to(device)
        load_checkpoint(checkpoint, model, None, device)
        model.eval()
        result = dict(checkpoint=str(checkpoint), step=payload.get('step'),
                      checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      splits={})
        del payload
        for split, rows in data.items():
            samples = score(model, tokenizer, rows, device)
            result['splits'][split] = dict(metrics=summarize(samples), samples=samples)
        results.append(result)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'results.json').write_text(json.dumps(
            dict(settings=settings, results=results), ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(dict(checkpoint=str(checkpoint), **{
            split: value['metrics']['all'] for split, value in result['splits'].items()})),
            flush=True)
        del model


if __name__ == '__main__':
    main()
