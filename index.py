import os, re, json
import numpy as np
from flask import Flask, request, jsonify

D = os.path.dirname(os.path.abspath(__file__))
V = json.load(open(os.path.join(D, "vocab.json"), encoding="utf-8"))
VOCAB, STOP = V["vocab"], set(V["stop"])
M = json.load(open(os.path.join(D, "meta.json"), encoding="utf-8"))
TITLES, URLS = M["titles"], M["urls"]
DATA = np.load(os.path.join(D, "index_a.npz"))["data"]
B = np.load(os.path.join(D, "index_b.npz"))
INDICES, INDPTR, IDF, CLAPS = B["indices"], B["indptr"], B["idf"], B["claps"]
N = len(TITLES)

def score(query):
    toks = [t for t in re.findall(r"(?u)\b\w\w+\b", query.lower()) if t not in STOP]
    terms = toks + [toks[i] + " " + toks[i + 1] for i in range(len(toks) - 1)]
    counts = {}
    for t in terms:
        j = VOCAB.get(t)
        if j is not None:
            counts[j] = counts.get(j, 0) + 1
    if not counts:
        return None
    w = {j: c * float(IDF[j]) for j, c in counts.items()}
    norm = float(np.sqrt(sum(v * v for v in w.values())))
    scores = np.zeros(N, dtype=np.float32)
    for j, v in w.items():
        s, e = INDPTR[j], INDPTR[j + 1]
        scores[INDICES[s:e]] += (v / norm) * DATA[s:e].astype(np.float32)
    return scores

def find_similar(query, k=10):
    s = score(query)
    if s is None:
        return []
    top = [int(i) for i in np.argsort(-s)[:50] if s[i] > 0]
    top = sorted(top, key=lambda i: CLAPS[i], reverse=True)[:k]
    return [{"title": TITLES[i], "url": URLS[i], "claps": int(CLAPS[i])} for i in top]

app = Flask(__name__)

@app.route("/", defaults={"path": ""}, methods=["GET", "POST"])
@app.route("/<path:path>", methods=["GET", "POST"])
def router(path):
    p = path.strip("/")
    if p.endswith("search"):
        q = request.args.get("q", "")
        if not q.strip():
            return jsonify({"error": "Provide q"}), 400
        return jsonify(find_similar(q))
    if p.endswith("similar"):
        data = request.get_json(silent=True) or {}
        query = (data.get("text") or "") + " " + " ".join(data.get("keywords") or [])
        if not query.strip():
            return jsonify({"error": "Provide text or keywords"}), 400
        return jsonify(find_similar(query))
    return jsonify({"message": "Use GET /search?q=your topic or POST /similar with text or keywords"})
