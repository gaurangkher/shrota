"""Render the anonymous review packets as an offline listening sheet."""
import html
import json
from pathlib import Path


def escape(value):
    return html.escape(str(value), quote=True)


def render(directory):
    packets = [json.loads(line) for line in (directory/"review_packets.jsonl").read_text().splitlines()]
    articles = []
    for record in packets:
        token = escape(record["candidate_id"])
        audio = escape(record["audio"])
        questions = {q["id"]: q["question"] for q in record["questions"]}
        answers = []
        for answer in record["answers"]:
            value = answer["answer"] if answer["answer"] is not None else "Abstained"
            refs = ", ".join(answer["evidence_ids"])
            answers.append(f'<dt>{escape(questions[answer["id"]])}</dt><dd>{escape(value)} <small>{escape(refs)}</small></dd>')
        evidence = [f'<li><b>{escape(e["id"])}</b> {escape(json.dumps(e["detail"], ensure_ascii=False))}</li>'
                    for e in record["evidence"]]
        articles.append(f'<article id="{token}"><h2>{token}</h2><audio controls preload="none" src="{audio}"></audio>'
                        f'<p>{escape(record["analysis"])}</p><dl>{"".join(answers)}</dl>'
                        f'<details><summary>Evidence</summary><ul>{"".join(evidence)}</ul></details></article>')
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Blinded listening review</title>
<style>body{font:17px/1.5 system-ui;color:#182629;max-width:48rem;margin:3rem auto;padding:0 1rem}
article{border-top:1px solid #cad2d2;padding:1rem 0 2rem}h2,small{font-family:monospace}dt{font-weight:600}
dd{margin:0 0 .75rem}li{overflow-wrap:anywhere}audio{width:min(100%,28rem)}a{color:#155b66}</style>
<h1>Blinded listening review</h1><p>Listen to each excerpt and rate the candidate using its ID.
Use the <a href="rubric.md">rubric</a> and your assigned sheet
(<a href="reviewer-1.csv">reviewer 1</a> or <a href="reviewer-2.csv">reviewer 2</a>).</p>"""
    (directory/"index.html").write_text(page+"".join(articles)+"</html>")

