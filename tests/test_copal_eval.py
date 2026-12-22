import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

from gatra.config import ModelConfig
from gatra.model import Gatra

spec = importlib.util.spec_from_file_location(
    'evaluate_copal', Path(__file__).parents[1] / 'scripts/evaluate_copal.py')
copal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(copal)


@torch.inference_mode()
def test_continuation_logprob_scores_only_choice_tokens_at_correct_offset():
    torch.manual_seed(0)
    model = Gatra(ModelConfig(n_embd=32, n_head=4, n_layer=2, block_size=32, dropout=0.0)).eval()
    context, continuation = [5, 9, 13, 2], [7, 1, 4]
    expected, prefix = 0.0, list(context)
    for token in continuation:
        logits, _ = model(torch.tensor([prefix]))
        expected += F.log_softmax(logits[0, -1].float(), dim=-1)[token].item()
        prefix.append(token)
    got = copal.continuation_logprob(model, context, continuation, torch.device('cpu'))
    assert abs(got - expected) < 1e-4


def test_colloquial_premise_without_period_keeps_last_word():
    context, choices = copal.request(dict(
        premise='Kulitnya bentol2', question='cause', choice1='Ia digigit nyamuk',
        choice2='Ia dipatok ayam'))
    assert context == 'Kulitnya bentol2 karena'
    assert choices == [' ia digigit nyamuk', ' ia dipatok ayam']
