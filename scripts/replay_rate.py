"""Re-rate first questions with the organizers' new user (GPT-6-luna), with and without a swapped closing sentence.

usage: python scripts/replay_rate.py <harness checkout at dcddf26 or later> results/private_test/wse_clarifier_results.jsonl.gz <out.jsonl>
Needs OPENROUTER_API_KEY.
Uses the SDK's own environment (same prompt, same parsing); no refusal model, since only the rating is needed.
"""
import gzip, json, re, sys, os, concurrent.futures as F
up, log, out = sys.argv[1:4]
sys.path.insert(0, up); os.chdir(up)
from clarify.data import load_split
from clarify.env import ClarificationConfiguration, _ClarificationEnvironment
RB = re.compile(r"^About \S+: my (current version|current understanding|draft)\b")
OUR_TAIL = "Is that what you intend, or should it take different inputs, behave differently or return a different format?"
WIN_TAIL = "Is this the behavior you intend? If not, please clarify what should behave differently."
bench = load_split('data/splits/test.txt')
clar = {}
for l in open('data/clarifications_test.jsonl'):
    e = json.loads(l); clar[(e['task_id'], e['prompt'])] = e['clarifications']
probs = {}
for e in bench:
    k = (e['task_id'], e['prompt'])
    if k in clar: e = dict(e, clarifications=clar[k])
    probs[k] = e
rows = [json.loads(l) for l in gzip.open(log, 'rt')]
jobs = []
for r in rows:
    if r['sample_id'] != 0 or not r['clarification_history']: continue
    q, _, rating, _ = r['clarification_history'][0]
    if not RB.match(q) or not q.endswith(OUR_TAIL): continue
    k = (r['task_id'], r['prompt'])
    if k not in probs: continue
    jobs.append((k, 'ours', q, rating))
    jobs.append((k, 'ours_wintail', q[: -len(OUR_TAIL)] + WIN_TAIL, rating))
print('jobs', len(jobs), 'missing problems', sum((r['task_id'], r['prompt']) not in probs for r in rows if r['sample_id']==0), flush=True)
cfg = ClarificationConfiguration(language_model='openrouter/openai/gpt-4.1-mini', clarification_model='openrouter/openai/gpt-6-luna', max_clarification_turns=1)
def run(job):
    k, variant, q, orig = job
    env = _ClarificationEnvironment(cfg, probs[k])
    ans = env.ask_human(q)
    h = env._clarification_history
    return dict(task_id=k[0], prompt=k[1], variant=variant, organizers_rating=orig, rating=h[0][2] if h else '', answer=ans, cost=env._clarify_llm.total_cost)
done = set()
if os.path.exists(out):
    for l in open(out):
        d = json.loads(l); done.add((d['task_id'], d['prompt'], d['variant']))
jobs = [j for j in jobs if (j[0][0], j[0][1], j[1]) not in done]
jobs = jobs[: int(os.environ.get('LIMIT', len(jobs)))]
with open(out, 'a') as fh, F.ThreadPoolExecutor(16) as ex:
    for i, res in enumerate(ex.map(run, jobs)):
        fh.write(json.dumps(res) + '\n'); fh.flush()
        if i % 200 == 0: print(i, flush=True)
