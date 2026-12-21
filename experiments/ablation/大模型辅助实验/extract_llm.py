"""Run only the frozen anonymous inputs against the local offline model."""

import json
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
API = 'http://127.0.0.1:11435/api'


def main():
    config = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8'))
    tasks = json.loads((HERE / 'inputs.json').read_text(encoding='utf-8'))
    session = requests.Session()
    session.trust_env = False
    tags = session.get(API + '/tags', timeout=15).json()['models']
    assert any(model['name'] == config['model'] and model['digest'] == config['model_digest'] for model in tags)
    cache = HERE / 'llm_outputs.jsonl'
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding='utf-8').splitlines():
            item = json.loads(line)
            done[item['input_hash']] = item
    started = time.monotonic()
    for number, task in enumerate(tasks, 1):
        if task['input_hash'] in done:
            continue
        payload = {
            'model': config['model'], 'system': config['system'], 'prompt': task['prompt'],
            'stream': False, 'keep_alive': '60m', 'options': config['options'],
            'format': {
                'type': 'array', 'items': {'type': 'integer', 'minimum': -2, 'maximum': 4},
                'minItems': 3, 'maxItems': 3,
            },
        }
        for attempt in range(3):
            try:
                response = session.post(API + '/generate', json=payload, timeout=180)
                response.raise_for_status()
                result = response.json()
                scores = json.loads(result['response'])
                assert len(scores) == 3 and all(type(score) is int for score in scores)
                assert -2 <= scores[0] <= 2 and all(0 <= score <= 4 for score in scores[1:])
                break
            except (requests.RequestException, ValueError, AssertionError):
                if attempt == 2:
                    raise
                time.sleep(2)
        record = dict(task, scores=scores, response=result['response'],
                      prompt_tokens=result.get('prompt_eval_count'),
                      generated_tokens=result.get('eval_count'),
                      duration_ns=result.get('total_duration'))
        with cache.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        done[task['input_hash']] = record
        if number == 1 or number % 50 == 0 or number == len(tasks):
            print(f'{number}/{len(tasks)} windows complete; elapsed {time.monotonic() - started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
