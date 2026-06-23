import os
import re
import json
import glob
import difflib
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# ====================== CONFIG ======================
# OpenAI Config
if not os.environ.get("OPENAI_API_KEY"):
    print("Please set your OPENAI_API_KEY environment variable.")
    exit(1)

client = OpenAI()
MODEL_NAME = "gpt-4o-mini"

# Data / runtime
DATASET_DIR = "dataset"
MAX_DOCS = 12 # Limit to 12 for speed, raise later
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

# Load embedding model locally
print("Loading local embedding model...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# ====================== UTILS ======================
def llm_complete(prompt, system=None, temperature=0.0, max_tokens=1200):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    
    resp = client.chat.completions.create(
        model=MODEL_NAME, 
        messages=messages,
        temperature=temperature, 
        max_tokens=max_tokens
    )
    return resp.choices[0].message.content

def embed(texts):
    if isinstance(texts, str):
        texts = [texts]
    return embedder.encode(texts)

def load_documents(directory, max_docs=None):
    paths = sorted(glob.glob(os.path.join(directory, "*.txt")))
    if max_docs:
        paths = paths[:max_docs]
    docs = []
    for p in paths:
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            docs.append({"doc_id": os.path.basename(p), "text": f.read()})
    return docs

def chunk_text(text, size, overlap):
    text = text.strip()
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text): break
        start = max(0, end - overlap)
    return chunks

def parse_json_triples(raw):
    if not raw: return []
    text = raw.strip()
    text = re.sub(r"^```[a-zA-Z]*", "", text).strip().strip("`").strip()
    try:
        data = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m: return []
        try:
            data = json.loads(m.group(0))
        except Exception:
            return []
    return data.get("triples", []) if isinstance(data, dict) else []

EXTRACT_SYSTEM = "You are an information-extraction engine that builds knowledge graphs from text."
def extract_triples_prompt(text):
    prompt = (
        "Extract the key ENTITIES and RELATIONSHIPS from the text below.\n"
        "Return ONLY valid JSON in this exact shape (no prose, no markdown):\n"
        '{"triples": [{"subject": "", "subject_type": "", "relation": "", "object": "", "object_type": ""}]}\n\n'
        "Guidelines:\n"
        "- subject/object must be specific named entities (company, sector, technology, product, place, person, metric).\n"
        "- relation is a short snake_case verb phrase: operates_in, invests_in, competes_with, located_in, produces, reported.\n"
        "- Use canonical, concise entity names. Skip vague pronouns.\n"
        "- Return at most 15 of the most important triples.\n\n"
        "Text:\n<<<\n" + text[:3500] + "\n>>>"
    )
    raw = llm_complete(prompt, system=EXTRACT_SYSTEM, max_tokens=1200)
    return parse_json_triples(raw)

def normalize(name):
    n = re.sub(r"\s+", " ", str(name)).strip()
    return n.strip(' .,:;"\'')

# ====================== PIPELINE ======================
def main():
    print("=== 1. Loading & Chunking ===")
    documents = load_documents(DATASET_DIR, MAX_DOCS)
    chunks = []
    for d in documents:
        for j, ctext in enumerate(chunk_text(d["text"], CHUNK_SIZE, CHUNK_OVERLAP)):
            chunks.append({"chunk_id": f"{d['doc_id']}::ch{j}", "doc_id": d["doc_id"], "text": ctext})
    print(f"Loaded {len(documents)} docs -> {len(chunks)} chunks")
    
    print("\n=== 2. Extracting Entities & Relations ===")
    all_triples = []
    for ch in tqdm(chunks, desc="Extracting triples via OpenAI"):
        try:
            triples = extract_triples_prompt(ch["text"])
        except Exception as e:
            print(f"API Error during extraction: {e}")
            break # Exit the loop if API is failing
            
        for t in triples:
            if not (t.get("subject") and t.get("object") and t.get("relation")): continue
            all_triples.append({
                "chunk_id": ch["chunk_id"], "doc_id": ch["doc_id"],
                "subject": str(t["subject"]).strip(),
                "subject_type": str(t.get("subject_type", "")).strip(),
                "relation": str(t["relation"]).strip(),
                "object": str(t["object"]).strip(),
                "object_type": str(t.get("object_type", "")).strip(),
            })
    print(f"Extracted {len(all_triples)} raw triples.")

    print("\n=== 3. Graph Construction ===")
    raw_entities = sorted({normalize(t[k]) for t in all_triples for k in ("subject", "object")} - {""})
    canonical, canon_list = {}, []
    for e in raw_entities:
        match = difflib.get_close_matches(e.lower(), [c.lower() for c in canon_list], n=1, cutoff=0.92)
        if match:
            canonical[e] = next(c for c in canon_list if c.lower() == match[0])
        else:
            canon_list.append(e)
            canonical[e] = e

    def canon(name):
        return canonical.get(normalize(name), normalize(name))

    G = nx.MultiDiGraph()
    entity_chunks = {}
    
    for t in all_triples:
        s, o = canon(t["subject"]), canon(t["object"])
        if not s or not o: continue
        G.add_node(s, type=t["subject_type"])
        G.add_node(o, type=t["object_type"])
        G.add_edge(s, o, relation=t["relation"], chunk_id=t["chunk_id"])
        entity_chunks.setdefault(s, set()).add(t["chunk_id"])
        entity_chunks.setdefault(o, set()).add(t["chunk_id"])
    
    print(f"Graph Built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Save Graph Image
    try:
        top_nodes = [n for n, _ in sorted(G.degree, key=lambda x: x[1], reverse=True)[:25]]
        if top_nodes:
            H = G.subgraph(top_nodes)
            plt.figure(figsize=(13, 9))
            pos = nx.spring_layout(H, k=0.6, seed=42)
            nx.draw_networkx_nodes(H, pos, node_size=900, node_color="#9ecae1")
            nx.draw_networkx_labels(H, pos, font_size=8)
            nx.draw_networkx_edges(H, pos, alpha=0.3, arrows=True)
            nx.draw_networkx_edge_labels(H, pos, font_size=6, edge_labels={(u, v): d["relation"] for u, v, d in H.edges(data=True)})
            plt.title("Knowledge Graph — Top Entities")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig("knowledge_graph.png")
            print("Saved graph image to knowledge_graph.png")
    except Exception as e:
        print(f"Graph drawing failed: {e}")

    print("\n=== 4. Flat RAG Index ===")
    class VectorIndex:
        def __init__(self):
            self.ids, self.meta, self.matrix = [], {}, None
        def build(self, items):
            vecs = embed([it["text"] for it in items])
            for i, it in enumerate(items):
                self.ids.append(it["chunk_id"])
                self.meta[it["chunk_id"]] = it
            m = np.vstack(vecs)
            self.matrix = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)
        def search(self, query, k=4):
            q = embed(query)[0]
            q = q / (np.linalg.norm(q) + 1e-9)
            sims = self.matrix @ q
            order = np.argsort(-sims)[:k]
            return [(self.ids[i], float(sims[i]), self.meta[self.ids[i]]) for i in order]

    vindex = VectorIndex()
    vindex.build(chunks)
    
    print("\n=== 5. Query Processing Setup ===")
    def link_entities(query, max_seeds=5):
        ql = query.lower()
        seeds = [n for n in G.nodes if n.lower() in ql]
        if not seeds:
            names = list(G.nodes)
            for token in re.findall(r"[A-Za-z][A-Za-z0-9&.\- ]{2,}", query):
                m = difflib.get_close_matches(token.strip().lower(), [x.lower() for x in names], n=1, cutoff=0.8)
                if m: seeds += [x for x in names if x.lower() == m[0] and x not in seeds]
        return sorted(set(seeds), key=lambda n: G.degree(n), reverse=True)[:max_seeds]

    def graphrag_answer(query, hops=2):
        seeds = link_entities(query)
        nodes, frontier = set(seeds), set(seeds)
        for _ in range(hops):
            nxt = set()
            for n in frontier:
                nxt.update(G.successors(n)); nxt.update(G.predecessors(n))
            nodes.update(nxt); frontier = nxt
            if len(nodes) >= 40: break
        sg = G.subgraph(list(nodes)[:40])
        
        facts = "\n".join(sorted({f"({u}) -[{d.get('relation','related_to')}]-> ({v})" for u, v, d in sg.edges(data=True)}))
        
        cids, texts = [], []
        for n in sg.nodes:
            for cid in entity_chunks.get(n, []):
                if cid not in cids: cids.append(cid)
        by_id = {c["chunk_id"]: c for c in chunks}
        for cid in cids[:6]:
            if cid in by_id: texts.append(f"[{cid}] " + by_id[cid]["text"][:600])
        evidence = "\n\n".join(texts)
        
        prompt = (
            "Answer the question using the KNOWLEDGE-GRAPH FACTS and SUPPORTING TEXT below. "
            "Reason across multiple connected facts (multi-hop) when needed. "
            "If the context is insufficient, say so.\n\n"
            f"QUESTION: {query}\n\nKNOWLEDGE-GRAPH FACTS:\n{facts or '(none)'}\n\nSUPPORTING TEXT:\n{evidence or '(none)'}\n\nANSWER:"
        )
        return llm_complete(prompt, max_tokens=500)

    def flat_rag_answer(query, k=4):
        hits = vindex.search(query, k=k)
        context = "\n\n".join(f"[{cid}] " + meta["text"][:700] for cid, _, meta in hits)
        prompt = (
            "Answer the question using ONLY the context passages below. "
            "If the answer is not in the context, say you don't have enough information.\n\n"
            f"QUESTION: {query}\n\nCONTEXT:\n{context}\n\nANSWER:"
        )
        return llm_complete(prompt, max_tokens=500)

    print("\n=== 6. Evaluating 20 Benchmark Questions ===")
    questions = [
        "How do zero-emission vehicle regulations impact EV market growth?",
        "What is the relationship between consumer incentives and electric vehicle adoption?",
        "Which metropolitan areas show the highest EV uptake, and what policies support this?",
        "How are charging infrastructure investments connected to EV sales?",
        "In what ways do utility company actions promote electric vehicle usage?",
        "How do state-level policies correlate with EV model availability?",
        "What are the major barriers to EV adoption mentioned in the text?",
        "How do battery technology advancements influence the cost of EVs?",
        "What role do tax credits play in consumer decision-making for buying EVs?",
        "How is the expansion of public charging networks linked to range anxiety?",
        "Which automotive manufacturers are leading the EV market share?",
        "How does the availability of home charging solutions affect EV ownership?",
        "What is the impact of supply chain disruptions on EV production?",
        "How do environmental regulations drive innovation within the auto sector?",
        "What are the economic implications of transitioning from ICEs to EVs?",
        "How do tech companies and automakers collaborate on autonomous driving?",
        "What trends are observed in the resale value of electric vehicles?",
        "How does grid capacity constraint relate to widespread EV adoption?",
        "What initiatives are being taken to improve EV battery recycling?",
        "How do consumer demographic factors correlate with purchasing an EV?"
    ]
    
    results = []
    for q in tqdm(questions, desc="Querying"):
        try:
            g_ans = graphrag_answer(q)
            f_ans = flat_rag_answer(q)
            results.append({"Question": q, "GraphRAG": g_ans, "FlatRAG": f_ans})
        except Exception as e:
            results.append({"Question": q, "GraphRAG": f"Error: {e}", "FlatRAG": f"Error: {e}"})

    pd.DataFrame(results).to_csv("evaluation_results.csv", index=False)
    print("Saved evaluation_results.csv")
    
    with open("cost_analysis.md", "w", encoding="utf-8") as f:
        f.write("# Cost Analysis\n")
        f.write(f"- Processed {len(chunks)} chunks.\n")
        f.write(f"- Model used: {MODEL_NAME} via OpenAI API.\n")
        f.write("- Token usage: OpenAI chat tokens for extraction and answering.\n")
        f.write(f"- Total questions evaluated: {len(questions)}\n")
        f.write("- Time: Relies on OpenAI API latency.\n")

    print("\n🎉 All tasks complete. Deliverables generated.")

if __name__ == "__main__":
    main()
