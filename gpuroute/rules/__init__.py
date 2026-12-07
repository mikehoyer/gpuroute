"""Placement and fanout rules as data (gpuroute/rules/placement.json, fanout.json).

Each rule file is {format, area, version, sources: {KEY: {title, file, url}}, rules: [...], profiles: {...}}.
A rule: {id, group, rule (text), key (dotted parameter name the code reads, or null for a documented-only rule),
value, unit, applies (when it applies), source (document key + page / section), tag (default | cited | derived |
unsourced), conflict (optional: what another source says and why this value was chosen)}.

The code never hard-codes a rule value: it asks `R.v('key')` and cites `R.cite('key')` in reports. A local override
file (same structure, `rules` only, matched by key) can be layered on top: `load('fanout', override='x.json')`.
"""
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


class Rules:
    def __init__(self, d):
        self.d = d
        self.by_key = {}
        self.by_id = {}
        for r in d['rules']:
            self.by_id[r['id']] = r
            if r.get('key'):
                if r['key'] in self.by_key:
                    raise ValueError(f"duplicate rule key {r['key']!r}")
                self.by_key[r['key']] = r
        self.profiles = d.get('profiles', {})
        self.sources = d.get('sources', {})

    def v(self, key, default=KeyError):
        if key not in self.by_key:
            if default is KeyError:
                raise KeyError(f'no rule with key {key!r} in {self.d["area"]} rules')
            return default
        return copy.deepcopy(self.by_key[key]['value'])

    def rule(self, key):
        return self.by_key[key]

    def cite(self, key):
        r = self.by_key[key]
        return f"{r['id']} {r['source']}"

    def ids(self):
        return [r['id'] for r in self.d['rules']]

    def override(self, rules):
        for o in rules:
            if o.get('key') in self.by_key:
                self.by_key[o['key']].update({k: v for k, v in o.items() if k != 'id'})
            else:
                self.d['rules'].append(o)
                if 'id' in o:
                    self.by_id[o['id']] = o
                if o.get('key'):
                    self.by_key[o['key']] = o


def load(area, override=None):
    """area: 'placement' | 'fanout'."""
    with open(os.path.join(HERE, f'{area}.json')) as f:
        d = json.load(f)
    if d.get('format') != 'gpuroute-rules' or d.get('area') != area:
        raise ValueError(f'{area}.json is not a valid gpuroute-rules file for {area!r}')
    R = Rules(d)
    if override:
        if isinstance(override, (str, os.PathLike)):
            with open(override) as f:
                o = json.load(f)
        else:
            o = override
        R.override(o.get('rules', []))
    return R


def validate(R):
    """Every rule has the fields the doc tables and the reports need; returns a list of problems."""
    bad = []
    for r in R.d['rules']:
        for f in ('id', 'group', 'rule', 'applies', 'source', 'tag'):
            if not r.get(f):
                bad.append(f"{r.get('id')}: missing {f}")
        if r.get('tag') not in ('default', 'cited', 'derived', 'unsourced'):
            bad.append(f"{r.get('id')}: tag {r.get('tag')!r}")
        if r.get('key') and 'value' not in r:
            bad.append(f"{r['id']}: key without value")
    return bad
