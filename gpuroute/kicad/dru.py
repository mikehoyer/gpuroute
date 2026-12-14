"""Minimal KiCad custom-rules (.kicad_dru) reader for the router: s-expressions, rule conditions, and the
constraints the router needs (clearance, hole_clearance, edge_clearance, hole_to_hole, track_width, via_diameter,
hole_size, annular_width).

Condition expressions are evaluated against a small property dict for item A and item B. Anything the evaluator does
not understand makes the condition evaluate to True (the rule is applied), which can only make routing more
conservative, never less.
"""
import re


def _strip_comments(text):
    """Strip '#' comments outside double-quoted strings."""
    out, q, i, n = [], False, 0, len(text)
    while i < n:
        c = text[i]
        if q:
            out.append(c)
            if c == '\\' and i + 1 < n:
                i += 1
                out.append(text[i])
            elif c == '"':
                q = False
        elif c == '"':
            q = True
            out.append(c)
        elif c == '#':
            while i < n and text[i] != '\n':
                i += 1
            continue
        else:
            out.append(c)
        i += 1
    return ''.join(out)


def _unescape(s):
    return re.sub(r'\\(.)', r'\1', s)


def sexp(text):
    """Parse s-expressions into nested lists of str (quoted strings unescaped with quotes removed)."""
    tokens = re.findall(r'\(|\)|"(?:[^"\\]|\\.)*"|[^\s()]+', _strip_comments(text))
    stack, cur = [], []
    for t in tokens:
        if t == '(':
            stack.append(cur)
            cur = []
        elif t == ')':
            if not stack:
                raise ValueError('unmatched closing parenthesis in .kicad_dru')
            done = cur
            cur = stack.pop()
            cur.append(done)
        else:
            cur.append(_unescape(t[1:-1]) if t.startswith('"') else t)
    return cur


UNITS = {'mm': 1.0, 'mil': 0.0254, 'th': 0.0254, 'in': 25.4, 'um': 1e-3, 'µm': 1e-3}


def length(s):
    m = re.fullmatch(r'([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(mm|mil|th|in|um|µm)?', s.strip(), re.IGNORECASE)
    if not m:
        raise ValueError(s)
    unit = (m.group(2) or 'mm').lower()
    return float(m.group(1)) * UNITS[unit]


class Unknown(Exception):
    pass


def _tokens(expr):
    return re.findall(r"'[^']*'|\"[^\"]*\"|&&|\|\||==|!=|<=|>=|<|>|!|\(|\)|[A-Za-z_][\w.]*(?:\([^)]*\))?", expr)


def evaluate(expr, A, B):
    """Evaluate a rule condition. A, B: dicts like {'NetClass': 'PoE', 'NetName': '/X', 'Type': 'Track'}."""
    toks = _tokens(expr)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        t = toks[pos[0]]
        pos[0] += 1
        return t

    def atom():
        t = take()
        if t == '(':
            v = orx()
            if take() != ')':
                raise ValueError('expected closing paren')
            return v
        if t == '!':
            v = atom()
            return None if (v is None or v is Unknown) else not v    # not (undecidable) stays undecidable
        if t[0] in '\'"':
            return t[1:-1]
        mc = re.fullmatch(r"([AB])\.hasNetclass\(\s*['\"]([^'\"]*)['\"]\s*\)", t, re.IGNORECASE)
        if mc:
            d = A if mc.group(1) == 'A' else B
            nc = d.get('NetClass', Unknown)
            if nc is Unknown:
                return Unknown
            ncs = nc if isinstance(nc, (list, tuple, set)) else [nc]
            target = mc.group(2).lower()
            return any(str(x).lower() == target for x in ncs)
        m = re.fullmatch(r'([AB])\.(\w+)', t)
        if m:
            d = A if m.group(1) == 'A' else B
            return d.get(m.group(2), Unknown)
        return Unknown

    def cmp_():
        left = atom()
        op = peek()
        if op in ('==', '!='):
            take()
            right = atom()
            if left is Unknown or right is Unknown:
                return None
            if isinstance(left, (list, tuple, set)):
                eq = any(str(x).lower() == str(right).lower() for x in left)
            else:
                eq = str(left).lower() == str(right).lower()
            return eq if op == '==' else not eq
        if op in ('<', '<=', '>', '>='):
            take()
            _ = atom()
            return None
        if left is Unknown:
            return None
        return bool(left) if left is not None else None

    def andx():
        v = cmp_()
        while peek() == '&&':
            take()
            w = cmp_()
            v = None if (v is None or w is None) and not (v is False or w is False) else (v and w)
        return v

    def orx():
        v = andx()
        while peek() == '||':
            take()
            w = andx()
            v = None if (v is None or w is None) and not (v is True or w is True) else (v or w)
        return v

    try:
        v = orx()
    except Exception:
        return True
    return True if v is None else bool(v)


def _is_copper_layer_spec(spec):
    if not spec:
        return True
    for part in str(spec).split(','):
        p = part.strip()
        if p in ('outer', 'inner', 'F.Cu', 'B.Cu', '?.Cu', '*.Cu') or p.endswith('.Cu'):
            return True
    return False


def load(path):
    """Returns a list of rules: dict(name, condition or None, layer or None, severity, constraints={type: {min/opt/max}})."""
    with open(path) as f:
        tree = sexp(f.read())
    rules = []
    for node in tree:
        if not isinstance(node, list) or len(node) < 2 or node[0] != 'rule':
            continue
        r = dict(name=node[1], condition=None, layer=None, severity='error', constraints={})
        for item in node[2:]:
            if not isinstance(item, list) or len(item) < 2:
                continue
            if item[0] == 'condition':
                r['condition'] = item[1]
            elif item[0] == 'layer':
                r['layer'] = item[1]
            elif item[0] == 'severity':
                r['severity'] = item[1]
            elif item[0] == 'constraint':
                c = {}
                for sub in item[2:]:
                    if isinstance(sub, list) and len(sub) >= 2 and sub[0] in ('min', 'opt', 'max'):
                        try:
                            c[sub[0]] = length(sub[1])
                        except ValueError:
                            pass
                r['constraints'][item[1]] = c
        if r['severity'] != 'ignore':
            rules.append(r)
    return rules


def matching_min(rules, ctype, A, B, both_orders=True):
    """Largest 'min' of every rule of type ctype whose condition holds for (A, B) or, if both_orders, (B, A)."""
    best = None
    for r in rules:
        c = r['constraints'].get(ctype)
        if not c or 'min' not in c:
            continue
        if not _is_copper_layer_spec(r['layer']):
            continue                        # silkscreen etc.
        ok = r['condition'] is None or evaluate(r['condition'], A, B) or \
            (both_orders and evaluate(r['condition'], B, A))
        if ok:
            best = c['min'] if best is None else max(best, c['min'])
    return best


def matching_opt(rules, ctype, A, B=None):
    """(min, opt, max) of the last matching rule of ctype for item A (single-item constraints like track_width)."""
    out = None
    for r in rules:
        c = r['constraints'].get(ctype)
        if not c or not _is_copper_layer_spec(r['layer']):
            continue
        if r['condition'] is None or evaluate(r['condition'], A, B or {}):
            out = c
    return out
