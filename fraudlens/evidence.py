"""Evidence graph and hybrid retrieval. No external data by default."""
import json,re
import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from .data import ROOT, history

CONCEPTS={
 "amount":"amount payment spending purchase unusually expensive price value size larger cost",
 "history":"history previous past prior baseline sparse historical record pattern transactions",
 "device":"device phone handset computer browser equipment hardware",
 "linkage":"shared multiple several accounts linked connection ownership overlap common association",
 "review":"human analyst review manual verify verification escalate decision oversight",
 "uncertainty":"uncertainty insufficient inconclusive confidence missing unknown verdict",
 "privacy":"privacy secret credentials personal sensitive information minimize data card",
 "merchant":"merchant seller vendor shop store retailer business",
 "novelty":"new novel unseen unfamiliar first replacement unrecognized never",
 "calibration":"calibration probability calibrated simulation model score drift representative",
 "audit":"audit log trace record evidence identifiers rationale documentation",
 "temporal":"temporal future leakage time retrospective chronology timestamp as-of"
}
def concept_vector(t):
    tokens=set(re.findall(r"[a-z]+",t.lower()))
    return np.array([sum(x in tokens for x in words.split()) for words in CONCEPTS.values()],dtype=float)

def graph_evidence(tx):
    g=nx.Graph(); rows=history(tx)+[tx]
    for row in rows:
        t=row["tx_id"]; g.add_node(t,kind="transaction",seq=row["seq"])
        for key in ("account_id","device_id","merchant_id"):
            entity=row[key]; g.add_node(entity,kind=key)
            g.add_edge(t,entity,relation=key)
    d=tx["device_id"]
    related=sorted({a for t in g.neighbors(d) for a in g.neighbors(t)
        if g.nodes[a]["kind"]=="account_id" and a!=tx["account_id"]})
    paths=[nx.shortest_path(g,tx["tx_id"],a) for a in related[:8]]
    # Keep the visualization bounded while ensuring all displayed edges are real.
    keep={tx["tx_id"]}|set(g.neighbors(tx["tx_id"]))|{v for p in paths for v in p}
    for r in reversed(rows[-10:]):
        keep.add(r["tx_id"]); keep.update(g.neighbors(r["tx_id"]))
    view=g.subgraph(keep)
    return {"id":"E-GRAPH","prior_linked_accounts":related,"prior_linked_account_count":len(related),
        "nodes":g.number_of_nodes(),"edges":g.number_of_edges(),"paths":paths,
        "view":{"nodes":[{"id":n,**attrs} for n,attrs in sorted(view.nodes(data=True))],
                "edges":[{"source":a,"target":b,**attrs} for a,b,attrs in sorted(view.edges(data=True))]},
        "note":"As-of transaction subgraph; linkage is not proof of fraud."}

class Retriever:
    def __init__(self, embedding_model=None):
        self.docs=json.loads((ROOT/"policies/policies.json").read_text())
        texts=[d["title"]+" "+d["text"] for d in self.docs]
        self.vec=TfidfVectorizer(ngram_range=(1,2),stop_words="english")
        # Domain concept descriptions extend the small corpus for local latent semantic analysis.
        corpus=texts+list(CONCEPTS.values())
        matrix=self.vec.fit_transform(corpus); self.matrix=matrix[:len(texts)]
        self.svd=TruncatedSVD(n_components=min(12,len(corpus)-1),random_state=42)
        self.svd.fit(matrix); self.dense=self.svd.transform(self.matrix)
        self.concepts=np.array([concept_vector(t)+np.array([2*(c in d["concepts"]) for c in CONCEPTS])
                                for t,d in zip(texts,self.docs)])
        self.embedding=None
        if embedding_model:
            from sentence_transformers import SentenceTransformer
            self.embedding=SentenceTransformer(embedding_model,local_files_only=True)
            self.dense=self.embedding.encode(texts,normalize_embeddings=True)
    def search(self,query,k=3,mode="hybrid",boost=None):
        q=self.vec.transform([query]); lex=cosine_similarity(q,self.matrix)[0]
        dense_query=self.embedding.encode([query],normalize_embeddings=True) if self.embedding else self.svd.transform(q)
        dense=np.maximum(0,cosine_similarity(dense_query,self.dense)[0])
        concept=cosine_similarity([concept_vector(query)],self.concepts)[0]
        semantic=.55*dense+.45*concept
        if mode=="lexical": scores=lex
        elif mode=="semantic": scores=semantic
        elif mode=="hybrid": scores=.5*lex+.5*semantic
        else: raise ValueError("Unknown retrieval mode")
        if boost: scores=scores+np.array([boost.get(d["id"],0) for d in self.docs])
        ranked=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
        return [{**self.docs[i],"similarity":float(scores[i]),"method":mode} for i in ranked[:k] if scores[i]>1e-9]
    def for_case(self,tx,graph,mode="graph"):
        query="human analyst review uncertainty"
        signals={"review":"E-RISK"}
        if graph["prior_linked_account_count"]:
            query+=" shared device linkage"; signals["linkage"]="E-GRAPH"
        if tx["device_new_to_account"]: query+=" unseen device novelty"; signals["novelty"]="E-RISK"
        if tx["prior_tx_count"]==0: query+=" insufficient history"; signals["history"]="E-RISK"
        elif tx["amount"]>tx["prior_mean_amount"]:
            query+=" unusual amount"; signals["amount"]="E-RISK"
        if mode!="graph": return self.search(query,3,mode)
        # Build an explicit evidence -> concept -> policy graph for graph-augmented retrieval.
        g=nx.Graph()
        for c,eid in signals.items(): g.add_edge(eid,c)
        for doc in self.docs:
            for c in doc["concepts"]: g.add_edge(c,doc["id"])
        paths={}
        for doc in self.docs:
            paths[doc["id"]]=[[eid,c,doc["id"]] for c,eid in signals.items() if g.has_edge(c,doc["id"])]
        boost={pid:.18*len(p) for pid,p in paths.items()}
        hits=self.search(query,3,"hybrid",boost)
        return [{**hit,"method":"graph","evidence_paths":paths[hit["id"]]} for hit in hits]
