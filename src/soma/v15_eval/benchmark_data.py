"""Pinned 11-suite external benchmark data and the exact 670-pair BLiMP slice.

Ported from the audited V8.4 package; all HF downloads use immutable revisions.
"""
from pathlib import Path
from typing import Dict
import json
import re

BLIMP = Path(__file__).with_name("blimp_fixed_670.jsonl")

# Official MMLU subject -> broad category mapping
MMLU_STEM = {
    "abstract_algebra", "astronomy", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_physics",
    "computer_security", "conceptual_physics", "electrical_engineering",
    "elementary_mathematics", "high_school_biology", "high_school_chemistry",
    "high_school_computer_science", "high_school_mathematics", "high_school_physics",
    "high_school_statistics", "machine_learning",
}
MMLU_HUMANITIES = {
    "formal_logic", "high_school_european_history", "high_school_us_history",
    "high_school_world_history", "international_law", "jurisprudence",
    "logical_fallacies", "moral_disputes", "moral_scenarios", "philosophy",
    "prehistory", "professional_law", "world_religions",
}
MMLU_SOCIAL = {
    "econometrics", "high_school_geography", "high_school_government_and_politics",
    "high_school_macroeconomics", "high_school_microeconomics", "high_school_psychology",
    "human_sexuality", "professional_psychology", "public_relations", "security_studies",
    "sociology", "us_foreign_policy",
}


def mmlu_category(subj: str) -> str:
    if subj in MMLU_STEM:
        return "STEM"
    if subj in MMLU_HUMANITIES:
        return "Humanities"
    if subj in MMLU_SOCIAL:
        return "Social_Sciences"
    return "Other"


def _preprocess_hellaswag(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text

def load_hf_benchmarks(gsm8k_n: int = 200, blimp_path: Path = BLIMP, *,
                       benchmarks=None, cache_dir=None, local_files_only=False) -> Dict[str, object]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    def read_split(repo, revision, filename):
        path = Path(hf_hub_download(
            repo_id=repo, repo_type="dataset", revision=revision, filename=filename,
            token=False, cache_dir=cache_dir, local_files_only=local_files_only,
        ))
        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as stream:
                return [json.loads(line) for line in stream]
        return pq.read_table(path).to_pylist()

    if not 0 <= gsm8k_n <= 1319:
        raise ValueError("gsm8k_n must be between 0 and 1319")
    out: Dict[str, object] = {}
    wanted = set(benchmarks) if benchmarks is not None else None

    for key, cfg in [("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge")]:
        if wanted is not None and key not in wanted:
            continue
        ds = read_split("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", f"{cfg}/test-00000-of-00001.parquet")
        rows = []
        for row in ds:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            gold = labels.index(row["answerKey"])
            rows.append(dict(id=row["id"], prompt=f"Question: {row['question'].strip()}\nAnswer:", choices=[f" {t.strip()}" for t in texts], gold=gold))
        out[key] = rows

    if wanted is None or "openbookqa" in wanted:
        ds = read_split("allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454", "main/test-00000-of-00001.parquet")
        out["openbookqa"] = [
            dict(
                id=r["id"],
                prompt=r["question_stem"].strip(),
                choices=[f" {t.strip()}" for t in r["choices"]["text"]],
                gold=r["choices"]["label"].index(r["answerKey"]),
            )
            for r in ds
        ]

    if wanted is None or "hellaswag" in wanted:
        ds = read_split("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "data/validation-00000-of-00001.parquet")
        out["hellaswag"] = [
            dict(
                id=int(r["ind"]),
                prompt=_preprocess_hellaswag(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize()),
                choices=[" " + _preprocess_hellaswag(e) for e in r["endings"]],
                gold=int(r["label"]),
            )
            for r in ds
        ]

    if wanted is None or "winogrande" in wanted:
        ds = read_split("allenai/winogrande", "01e74176c63542e6b0bcb004dcdea22d94fb67b5", "winogrande_xl/validation-00000-of-00001.parquet")
        wg = []
        for i, r in enumerate(ds):
            sent = r["sentence"]
            idx = sent.index("_")
            head = sent[:idx].rstrip()
            tail = sent[idx + 1 :]
            wg.append(dict(id=i, prefixes=[(head + " " + r["option1"]).strip(), (head + " " + r["option2"]).strip()], continuation=tail, gold=int(r["answer"]) - 1))
        out["winogrande"] = wg

    if wanted is None or "boolq" in wanted:
        ds = read_split("google/boolq", "35b264d03638db9f4ce671b711558bf7ff0f80d5", "data/validation-00000-of-00001.parquet")
        bq = []
        for i, r in enumerate(ds):
            q = r["question"].strip()
            if not q.endswith("?"):
                q += "?"
            bq.append(dict(id=i, prompt=f"{r['passage'].strip()}\nQuestion: {q}\nAnswer:", gold=(0 if bool(r["answer"]) else 1)))
        out["boolq"] = bq

    if wanted is None or "mmlu" in wanted:
        ds = read_split("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "all/test-00000-of-00001.parquet")
        mmlu = []
        for i, r in enumerate(ds):
            subj = r["subject"]
            c = r["choices"]
            prompt = (
                f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
                f"{r['question'].strip()}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\nAnswer:"
            )
            mmlu.append(dict(id=i, subject=subj, category=mmlu_category(subj), prompt=prompt, gold=int(r["answer"])))
        out["mmlu"] = mmlu

    if wanted is None or "lambada" in wanted:
        ds = read_split("EleutherAI/lambada_openai", "900124bf3b8235c6daf21033af9948b3f07346c4", "data/lambada_test_en.jsonl")
        lamb = []
        for i, r in enumerate(ds):
            text = r["text"].rstrip()
            idx = text.rfind(" ")
            if idx > 0:
                lamb.append(dict(id=i, prefix=text[:idx], continuation=text[idx:]))
        out["lambada"] = lamb

    if wanted is None or "blimp" in wanted:
        blimp_rows = []
        with blimp_path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                blimp_rows.append(dict(id=i, uid=r["UID"], field=r["field"], good=r["sentence_good"], bad=r["sentence_bad"]))
        out["blimp"] = blimp_rows

    if wanted is None or "wikitext103" in wanted:
        ds = read_split("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3", "wikitext-103-raw-v1/validation-00000-of-00001.parquet")
        out["wikitext103"] = "\n\n".join(r["text"] for r in ds if r["text"] and r["text"].strip())

    if gsm8k_n > 0 and (wanted is None or "gsm8k" in wanted):
        ds = read_split("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet")
        gsm = []
        for i, r in enumerate(ds):
            if i >= gsm8k_n:
                break
            m = re.search(r"####\s*(-?[\d,\.]+)", r["answer"])
            gold = m.group(1).replace(",", "").strip() if m else ""
            gsm.append(dict(id=i, question=r["question"].strip(), gold=gold))
        out["gsm8k"] = gsm

    expected = dict(arc_easy=2376, arc_challenge=1172, openbookqa=500,
                    hellaswag=10042, winogrande=1267, boolq=3270, mmlu=14042,
                    lambada=5153, blimp=670)
    if gsm8k_n:
        expected["gsm8k"] = gsm8k_n
    for name, count in expected.items():
        if (wanted is None or name in wanted) and len(out[name]) != count:
            raise ValueError(f"Wrong benchmark split/count: {name}: {len(out[name])} != {count}")
    if "boolq" in out and set(r["gold"] for r in out["boolq"]) != {0, 1}:
        raise ValueError("BoolQ must contain both Yes and No labels")
    if "blimp" in out and len({r["uid"] for r in out["blimp"]}) != 67:
        raise ValueError("BLiMP slice must cover 67 categories")
    return out
