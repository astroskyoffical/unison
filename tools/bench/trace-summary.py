"""Per-pass GPU time per frame from the layer's trace.json (game GPU)."""
import json, collections, re, sys
t = json.load(open(sys.argv[1] if len(sys.argv) > 1 else r'C:\src\unison\target\live\trace.json'))
n = len(t['frames'])
by = collections.defaultdict(float)
tot = 0
for f in t['frames']:
    for p in f['passes']:
        m = re.search(r'\((\d+x\d+)', p['name'])
        key = (p['name'].split(' ')[0] + ' ' + (m.group(1) if m else p['name']))
        by[key] += p['gpu_ms'] / n
        tot += p['gpu_ms'] / n
print(f'{n} frames, timed GPU work {tot:.2f} ms/frame')
for k, v in sorted(by.items(), key=lambda x: -x[1])[:10]:
    print(f'{v:7.2f} ms  {k}')
