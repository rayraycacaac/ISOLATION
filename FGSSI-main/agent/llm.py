# -*- coding: utf-8 -*-
"""本地小模型客户端（Ollama HTTP API）。

约定：模型只负责"从固定工具集里选一个"，不做自由推理，所以提示词严格、输出严格解析。
解析失败时由上层回退到规则策略，保证整条链路不会因为模型抽风而中断。
"""

import json
import re
import urllib.request

THINK_RE = re.compile(r'<think.*?</think\s*>', re.S | re.I)


class OllamaLLM:
    def __init__(self, model='deepseek-r1:1.5b', host='http://127.0.0.1:11434', timeout=300):
        self.model = model
        self.host = host.rstrip('/')
        self.timeout = timeout
        self.calls = 0
        self.last_latency = 0.0

    def available(self):
        try:
            with urllib.request.urlopen(self.host + '/api/tags', timeout=3) as r:
                tags = json.loads(r.read().decode('utf-8'))
            names = [m['name'] for m in tags.get('models', [])]
            return any(n == self.model or n.startswith(self.model.split(':')[0]) for n in names), names
        except Exception:
            return False, []

    def generate(self, prompt, num_predict=96, temperature=0.0, json_mode=False):
        import time
        payload = {
            'model': self.model,
            'prompt': prompt,
            'stream': False,
            'options': {'temperature': temperature, 'num_predict': num_predict,
                        'top_p': 0.9, 'repeat_penalty': 1.0},
        }
        if json_mode:
            # 关键：强制 JSON 语法解码，小模型就不会"思考"到把输出截断
            payload['format'] = 'json'
        req = urllib.request.Request(
            self.host + '/api/generate',
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            body = json.loads(r.read().decode('utf-8'))
        self.last_latency = time.time() - t0
        self.calls += 1
        return self._clean(body.get('response', ''))

    @staticmethod
    def _clean(text):
        text = THINK_RE.sub('', text)
        text = re.sub(r'</?think>', '', text, flags=re.I)
        return text.strip()

    # ------------------------------------------------------------------
    def choose_operator(self, ops, long_stats, short_trials, baseline_f, top_k=1):
        """让模型从候选算子中挑一个；返回 (name, reason, raw, used_fallback)。"""
        lines = [
            'You are an agent doing feature selection for a graph source-identification model.',
            'Baseline F-score = %.4f. Pick ONE operator to add as an extra input channel.' % baseline_f,
            '',
            'Operators:',
        ]
        for i, (name, desc) in enumerate(ops.items(), 1):
            st = long_stats.get(name, {})
            hist = 'no history'
            if st.get('trials'):
                hist = 'tried %d time(s), mean_dF=%+.4f, best=%+.4f' % (
                    st['trials'], st['mean_delta'], st.get('best', 0.0))
            tried = ' [ALREADY TRIED THIS ROUND]' if name in short_trials else ''
            lines.append('%d. %s :: %s :: %s%s' % (i, name, desc, hist, tried))
        lines += [
            '',
            'Rules: never pick an operator marked ALREADY TRIED. Prefer operators whose history is',
            'positive or unknown, and operators that encode propagation history (who got infected',
            'early, who supported the spread) when the baseline is weak.',
            '',
            'Reply with STRICT JSON only, no markdown:',
            '{"op_id": <integer between 1 and %d>, "reason": "<short reason in Chinese, under 20 chars>"}' % len(ops),
        ]
        prompt = '\n'.join(lines)
        raw = self.generate(prompt, num_predict=96, json_mode=True)
        pick = self._parse_choice(raw, ops, short_trials)
        if pick is None:
            return None, None, raw, True
        idx, reason = pick
        return list(ops.keys())[idx], reason, raw, False

    @staticmethod
    def _parse_choice(raw, ops, short_trials):
        names = list(ops.keys())
        oid, reason = None, ''
        # 1) 整段就是 JSON
        try:
            obj = json.loads(raw)
            oid = obj.get('op_id', obj.get('id'))
            reason = str(obj.get('reason', ''))
        except Exception:
            # 2) 从混杂文本里抠 op_id 字段（不要用"最后一个数字"，理由里常含数字）
            m = re.search(r'["\']?op_id["\']?\s*[:=]\s*(\d+)', raw) or \
                re.search(r'["\']?id["\']?\s*[:=]\s*(\d+)', raw)
            if m:
                oid = int(m.group(1))
            mr = re.search(r'"reason"\s*:\s*"([^"]{0,80})', raw)
            reason = mr.group(1) if mr else ''
        if isinstance(oid, str) and oid.strip().isdigit():
            oid = int(oid.strip())
        if not isinstance(oid, int):
            return None
        # 允许 1-based 或 0-based，且必须落在"没试过"的算子上
        for cand in (oid - 1, oid):
            if 0 <= cand < len(names) and names[cand] not in short_trials:
                return cand, reason[:40]
        return None
