"""Serve the trained Organos-WM 50M checkpoint on CPU as a local text-continuation page.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/wm50m_serve.py --ckpt ~/.cache/wm50m-eval/final.pkl
Then open http://127.0.0.1:8765

Base model (no chat tuning): it continues your text. No KV cache: each new token re-runs the
forward pass over the last `max_context` tokens, right-padded to a bucket (compiled once per bucket).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from tokenizers import Tokenizer

from organos_wm.config import WMConfig
from organos_wm.model import forward_hidden

BUCKETS = (64, 128, 256, 512)
ROOT = Path(__file__).resolve().parent.parent

PAGE = """<!doctype html><meta charset=utf-8><title>Organos-WM 50M</title>
<style>body{font:16px system-ui;max-width:860px;margin:2em auto;padding:0 1em}
textarea{width:100%;height:14em;font:15px ui-monospace,monospace}
label{display:inline-block;margin:.3em 1em .3em 0}input{width:5em}
#out{white-space:pre-wrap;font:15px ui-monospace,monospace;border:1px solid #888;padding:.7em;min-height:6em;margin-top:1em}
.p{color:#06c}</style>
<h2>Organos-WM 50M <small>(base model: it continues your text)</small></h2>
<textarea id=ptxt>The history of the city began when</textarea><br>
<label>max tokens <input id=n type=number value=120></label>
<label>temperature <input id=t type=number step=0.05 value=0.8></label>
<label>top-k <input id=k type=number value=40></label>
<label>top-p <input id=p type=number step=0.05 value=0.95></label>
<label>repeat pen <input id=r type=number step=0.05 value=1.1></label>
<label>seed <input id=s type=number value=0></label><br>
<button id=go>Generate</button> <button id=stp disabled>Stop</button> <span id=info></span>
<div id=out></div>
<script>
let ctl;
go.onclick=async()=>{
  ctl=new AbortController(); go.disabled=true; stp.disabled=false; info.textContent='running...';
  out.innerHTML=''; const pre=document.createElement('span'); pre.className='p'; pre.textContent=ptxt.value;
  const gen=document.createElement('span'); out.append(pre,gen);
  try{
    const r=await fetch('/generate',{method:'POST',signal:ctl.signal,body:JSON.stringify({
      prompt:ptxt.value,max_new_tokens:+n.value,temperature:+t.value,top_k:+k.value,
      top_p:+p.value,repetition_penalty:+r_.value,seed:+s.value})});
    if(!r.ok){info.textContent=(await r.json()).error;return}
    const rd=r.body.getReader(),dec=new TextDecoder();let buf='';
    for(;;){const {done,value}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});
      let i;while((i=buf.indexOf('\\n'))>=0){const line=buf.slice(0,i);buf=buf.slice(i+1);if(!line)continue;
        const m=JSON.parse(line);if(m.text)gen.textContent+=m.text;
        if(m.done)info.textContent=m.n_tokens+' tokens, '+m.seconds.toFixed(1)+' s'}}
  }catch(e){if(e.name!='AbortError')info.textContent='error: '+e}
  finally{go.disabled=false;stp.disabled=true}
};
stp.onclick=()=>ctl&&ctl.abort();
const r_=document.getElementById('r');
</script>"""


def load_model(path: Path):
    with open(path, "rb") as f:
        ck = pickle.load(f)
    if ck.get("params_dtype") != "bf16_u16":
        raise ValueError(f"unexpected params_dtype {ck.get('params_dtype')!r}")

    def conv(a):
        a = np.asarray(a)
        if a.dtype == np.uint16:
            return jnp.asarray(a).view(jnp.bfloat16).astype(jnp.float32)
        return jnp.asarray(a)

    cfg = replace(WMConfig(**ck["cfg"]), compute_dtype="float32")
    params = jax.tree_util.tree_map(conv, ck["params"])
    aux = jax.tree_util.tree_map(conv, ck["aux_state"])
    return params, aux, cfg, int(ck["step"])


class Generator:
    def __init__(self, params, aux, cfg):
        self.params, self.aux, self.cfg = params, aux, cfg
        self.fns: dict[int, object] = {}

    def _fn(self, bucket: int):
        if bucket not in self.fns:
            cfg = replace(self.cfg, seq_len=bucket)

            def f(p, a, toks, last):
                h, _, _ = forward_hidden(toks, p, a, cfg)
                raw = h[0, last] @ p["head"].astype(h.dtype)
                cap = float(cfg.logit_softcap)
                return cap * jnp.tanh(raw / cap) if cap > 0 else raw

            self.fns[bucket] = jax.jit(f)
        return self.fns[bucket]

    def logits(self, ids: list[int]) -> np.ndarray:
        n = len(ids)
        bucket = next(b for b in BUCKETS if b >= n)
        arr = np.ones((1, bucket), dtype=np.int32)  # right pad: causal model, so padding cannot leak left
        arr[0, :n] = ids
        out = self._fn(bucket)(self.params, self.aux, jnp.asarray(arr), n - 1)
        return np.asarray(out, dtype=np.float64)

    def warm(self):
        for b in BUCKETS:
            t0 = time.time()
            self.logits([self.cfg.eot_id] * min(b, 4) + [5] * (b - min(b, 4)))
            print(f"compiled bucket {b} in {time.time() - t0:.1f}s", flush=True)


def sample(logits, temperature, top_k, top_p, rep, seen, rng):
    lg = logits.copy()
    if rep != 1.0 and seen:
        idx = np.fromiter(set(seen), dtype=np.int64)
        v = lg[idx]
        lg[idx] = np.where(v > 0, v / rep, v * rep)
    if temperature == 0:
        return int(np.argmax(lg))
    lg = lg / temperature
    if top_k > 0:
        kth = np.sort(lg)[-min(top_k, lg.size)]
        lg = np.where(lg < kth, -np.inf, lg)
    pr = np.exp(lg - lg.max())
    pr /= pr.sum()
    if top_p < 1.0:
        order = np.argsort(-pr)
        cum = np.cumsum(pr[order])
        keep = order[: int(np.searchsorted(cum, top_p) + 1)]
        mask = np.zeros_like(pr)
        mask[keep] = pr[keep]
        pr = mask / mask.sum()
    return int(rng.choice(pr.size, p=pr))


def parse_request(body: bytes) -> dict:
    try:
        d = json.loads(body)
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e}")
    if not isinstance(d, dict) or not isinstance(d.get("prompt"), str):
        raise ValueError("'prompt' (string) is required")
    out = {
        "prompt": d["prompt"],
        "max_new_tokens": int(d.get("max_new_tokens", 120)),
        "temperature": float(d.get("temperature", 0.8)),
        "top_k": int(d.get("top_k", 40)),
        "top_p": float(d.get("top_p", 0.95)),
        "repetition_penalty": float(d.get("repetition_penalty", 1.1)),
        "seed": int(d.get("seed", 0)),
    }
    if not 1 <= out["max_new_tokens"] <= 2000:
        raise ValueError("max_new_tokens must be 1..2000")
    if out["temperature"] < 0 or out["top_k"] < 0 or not 0 < out["top_p"] <= 1 or out["repetition_penalty"] < 1:
        raise ValueError("temperature>=0, top_k>=0, 0<top_p<=1, repetition_penalty>=1 required")
    return out


def make_server(gen: Generator, tok: Tokenizer, host: str, port: int, max_context: int):
    lock = threading.Lock()
    eot = gen.cfg.eot_id

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path != "/":
                return self._json(404, {"error": "not found"})
            b = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            if self.path != "/generate":
                return self._json(404, {"error": "not found"})
            try:
                req = parse_request(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except (ValueError, TypeError) as e:
                return self._json(400, {"error": str(e)})
            if not lock.acquire(blocking=False):
                return self._json(503, {"error": "busy"})
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                ids = [eot] + tok.encode(req["prompt"], add_special_tokens=False).ids
                new: list[int] = []
                emitted = ""
                rng = np.random.default_rng(req["seed"])
                t0 = time.time()
                for _ in range(req["max_new_tokens"]):
                    lg = gen.logits((ids + new)[-max_context:])
                    t = sample(lg, req["temperature"], req["top_k"], req["top_p"],
                               req["repetition_penalty"], ids + new, rng)
                    if t == eot:
                        break
                    new.append(t)
                    text = tok.decode(new)
                    if text.endswith("�"):  # partial UTF-8 character: wait for the next token
                        continue
                    piece, emitted = text[len(emitted):], text
                    if piece:
                        self.wfile.write((json.dumps({"text": piece}) + "\n").encode())
                        self.wfile.flush()
                tail = tok.decode(new)[len(emitted):]
                if tail:
                    self.wfile.write((json.dumps({"text": tail}) + "\n").encode())
                self.wfile.write((json.dumps({"done": True, "n_tokens": len(new),
                                              "seconds": time.time() - t0}) + "\n").encode())
            except (BrokenPipeError, ConnectionResetError):
                pass  # browser pressed Stop
            finally:
                lock.release()

    return ThreadingHTTPServer((host, port), H)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "data_32k_20b" / "tokenizer_32k.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--max-context", type=int, default=512)
    ap.add_argument("--no-warm", action="store_true", help="skip compiling all buckets at start")
    a = ap.parse_args()
    if a.max_context > BUCKETS[-1]:
        print(f"--max-context must be <= {BUCKETS[-1]}", file=sys.stderr)
        return 2
    for p in (a.ckpt, a.tokenizer):
        if not p.exists():
            print(f"missing file: {p}", file=sys.stderr)
            return 2
    params, aux, cfg, step = load_model(a.ckpt)
    print(f"loaded step {step}, backend {jax.default_backend()}", flush=True)
    gen = Generator(params, aux, cfg)
    tok = Tokenizer.from_file(str(a.tokenizer))
    if not a.no_warm:
        gen.warm()
    srv = make_server(gen, tok, a.host, a.port, a.max_context)
    print(f"READY http://{a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
