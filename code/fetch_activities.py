# -*- coding: utf-8 -*-
"""Fetch IC50 activities for additional ChEMBL targets (server-side).
Targets chosen: well-populated single proteins, kinase + protease mix:
  CHEMBL279  KDR (VEGFR2, kinase)
  CHEMBL260  MAPK14 (p38a, kinase)
  CHEMBL301  CDK2 (kinase)
  CHEMBL204  Thrombin (protease)
  CHEMBL244  Factor Xa (protease)
Output: activities_<target>.json  {"activities": [{target,mol,smiles,pic50,std_type}]}
"""
import json
import time
import urllib.request

TARGETS = ["CHEMBL279", "CHEMBL260", "CHEMBL301", "CHEMBL204", "CHEMBL244"]
BASE = "https://www.ebi.ac.uk/chembl/api/data"


def fetch(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:
            print("retry", attempt, e, flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("fetch failed: " + url)


def main():
    for tgt in TARGETS:
        acts = []
        url = (f"{BASE}/activity.json?target_chembl_id={tgt}"
               f"&standard_type=IC50&pchembl_value__isnull=false"
               f"&limit=1000")
        while url:
            d = fetch(url)
            for a in d["activities"]:
                if a.get("canonical_smiles") and a.get("pchembl_value"):
                    acts.append({
                        "target": tgt,
                        "mol": a.get("molecule_chembl_id"),
                        "smiles": a["canonical_smiles"],
                        "pic50": float(a["pchembl_value"]),
                        "std_type": "IC50",
                    })
            url = d["page_meta"]["next"]
            if url and url.startswith("/"):
                url = "https://www.ebi.ac.uk" + url
        out = f"activities_{tgt}.json"
        json.dump({"activities": acts}, open(out, "w"))
        print(tgt, "records", len(acts), "->", out, flush=True)


if __name__ == "__main__":
    main()
