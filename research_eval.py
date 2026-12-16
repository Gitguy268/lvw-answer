"""Private MS MARCO validation sanity check. No MS MARCO examples enter training or publication."""
import json
from urllib.parse import urlsplit
import pyarrow.parquet as pq

from answer import ABSTAIN, infer, load_model, parse, prompt
from collect import DATA


def evaluate():
    source = pq.ParquetFile(DATA / "v2.1/validation-00000-of-00001.parquet")
    samples = next(source.iter_batches(batch_size=100)).to_pylist()
    inputs = []
    for sample in samples:
        passages = sample["passages"]
        hits = [dict(title=urlsplit(url).hostname or "", content=content)
                for url, content in zip(passages["url"], passages["passage_text"])][:5]
        inputs.append(prompt(dict(question=sample["query"], results=hits)))
    model = load_model(DATA / "mlx-base", "private/adapters")
    answers = []
    for i in range(0, len(inputs), 8):
        answers.extend(infer(model, inputs[i:i+8]))
    refs, selected, abstain, missing = 0, 0, 0, 0
    for sample, answer in zip(samples, answers, strict=True):
        labels = sample["passages"]["is_selected"][:5]
        if sample["answers"] == ["No Answer Present."]:
            missing += 1
            abstain += answer == ABSTAIN
        parsed = parse(answer, len(labels))
        if parsed:
            refs += len(parsed[1])
            selected += sum(labels[i-1] == 1 for i in parsed[1])
    report = dict(queries=len(answers), unanswerable=missing, abstained=abstain,
                  citations=refs, selected_passage_citations=selected)
    print(report)
    (DATA / "research.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    evaluate()
