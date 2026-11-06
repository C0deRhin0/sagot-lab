"""Ensure a prepared training curriculum remains consumable by evaluation."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_context_curriculum import build
from qlora_support.core import digest, dump_json, dump_jsonl
from qlora_support.evaluation import evaluate


class WordTokenizer:
    def __init__(self):
        self.words = {}

    def encode(self, text, **kwargs):
        return [self.words.setdefault(word, len(self.words) + 10) for word in text.split()]

    def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
        roles = {'system': 1, 'user': 2, 'assistant': 3}
        tokens = []
        for message in messages:
            tokens += [roles[message['role']], *self.encode(message['content']), 4]
        if add_generation_prompt:
            tokens.append(3)
        return tokens


def test_curriculum_manifest_supports_immutable_evaluation(tmp_path, monkeypatch):
    tokenizer = WordTokenizer()
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)))
    bundle = tmp_path / 'parent'
    (bundle / 'sft').mkdir(parents=True)
    doc = {'document_id': 'export', 'title': 'Export', 'version': '1',
           'effective_date': '2026-01-01', 'status': 'approved',
           'authority_level': 'authoritative', 'confidentiality_classification': 'public',
           'conflict_reviewed': True, 'source_ids': ['original-export'],
           'text': '# Export\n## Format\nExports are Markdown.'}
    dump_jsonl(bundle / 'knowledge.jsonl', [doc])
    dump_json(bundle / 'policy.json', {'instructions': 'Use only supplied facts.'})
    dump_jsonl(bundle / 'benchmark.jsonl', [{'eval_id': 'dev',
               'customer_query': 'Export format?', 'authoritative_source_ids': ['export']}])
    dump_json(bundle / 'preparation.json', {'benchmark_sha256': digest(bundle / 'benchmark.jsonl')})
    rehearsal = {'messages': [{'role': 'user', 'content': 'Hello'},
                             {'role': 'assistant', 'content': 'Hello.'}]}
    for split in ('train', 'valid', 'test'):
        dump_jsonl(bundle / 'sft' / (split + '.jsonl'), [rehearsal])
    final = tmp_path / 'final.jsonl'
    dump_jsonl(final, [{'customer_query': 'How can I change my account password?'}])
    recipe = tmp_path / 'recipe.json'
    dump_json(recipe, [{'id': 'one', 'sources': ['export'], 'reviewed': True,
                        'query': 'What type of file can I download?',
                        'answer': 'Exports are Markdown.'}])
    output = tmp_path / 'curriculum'
    manifest = build(bundle, recipe, bundle / 'sft/train.jsonl', final, 'fixture', output)
    assert manifest['benchmark_sha256'] == digest(bundle / 'benchmark.jsonl')
    assert (output / 'benchmark.jsonl').read_bytes() == (bundle / 'benchmark.jsonl').read_bytes()
    config = {'bundle': str(output), 'base': {'backend': 'mock'},
              'finetuned': {'backend': 'mock'}, 'baseline_retrieval': {'backend': 'bm25'}}
    result = evaluate(config, tmp_path / 'evaluation', 'B')
    assert result['modes']['B']['cases'] == 1
    assert result['synthetic'] is True
    assert json.loads((output / 'preparation.json').read_text()) == manifest
