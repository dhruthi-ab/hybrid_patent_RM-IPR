import numpy as np
import pandas as pd
from claim_evidence_upgrade.evidence import ClaimEvidenceAnalyzer
class FakeModel:
    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        out=[]
        for t in texts:
            t=str(t).lower()
            out.append([1.,0.] if "sensor" in t else ([0.,1.] if "processor" in t else [0.70710678,0.70710678]))
        arr=np.asarray(out,float); arr/=np.linalg.norm(arr,axis=1,keepdims=True); return arr
def test_matching_passage_and_safe_indicator():
    a=ClaimEvidenceAnalyzer(FakeModel())
    row=pd.Series({"patent_id":"US-TEST-1","claims":"A sensor configured to detect a physical parameter.","abstract":"A processor receives the detected parameter.","source_url":"https://example.test/patent"})
    r=a.analyze("A sensor configured to detect a physical parameter.",row)
    assert r[0]["evidence_indicator"]=="Strong similarity-based evidence"
    assert "sensor configured to detect" in r[0]["matching_passage"].lower()
    assert r[0]["source_patent_id"]=="US-TEST-1" and r[0]["legal_conclusion"] is False
def test_missing_source_is_explicit():
    r=ClaimEvidenceAnalyzer(FakeModel()).analyze("A system configured to operate.",pd.Series({"patent_id":"US-TEST-2"}))
    assert r[0]["indicator_code"]=="NO_SOURCE_PASSAGE" and r[0]["matching_passage"]==""
