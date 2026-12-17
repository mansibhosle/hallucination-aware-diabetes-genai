from collections import Counter
from ..storage.sqlite import connect

def snapshot(db_path: str) -> dict:
    con=connect(db_path)
    try:
        rows=con.execute("SELECT decision, confidence, risk_class FROM interactions").fetchall()
    finally:
        con.close()
    if not rows: return {"count":0}
    decisions=Counter(r[0] for r in rows); risks=Counter(r[2] for r in rows)
    return {"count":len(rows),"answer_rate":decisions.get("ANSWER",0)/len(rows),"abstain_rate":1-decisions.get("ANSWER",0)/len(rows),"avg_confidence":sum(r[1] or 0 for r in rows)/len(rows),"decisions":dict(decisions),"risk_classes":dict(risks)}
