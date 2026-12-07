"""Send the eval questions to /ask and score the answers.

Run with:  python3 evals/run.py                      (LangChain version on port 8001)
           python3 evals/run.py --url http://host:8001 --verbose

Only the standard library is used, and the service is called over HTTP like any client,
so the script does not depend on how the service is built.

Each question gets these checks:

  answerable questions
    retrieved   an expected page is among the sources (the rank is reported), or every
                expected page when the question sets all_pages
    answered    the answer does not say the sources do not answer
    cited       the answer cites a source on an expected page
  questions the sources cannot answer
    declined    the answer says the sources do not answer, and cites nothing
  every question
    valid refs  every [n] in the answer is a source that was returned
    flags       the response's `cited` flags match the [n] in the answer

A question passes when all its checks pass. Exit status is 1 if any question fails.
When GITHUB_STEP_SUMMARY is set (in GitHub Actions), a Markdown report is added to it.
"""

import argparse
import json
import os
import re
import sys
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

QUESTIONS = Path(__file__).parent / "questions.toml"

# "[2]" and "[1, 3, 4]"
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

# How the model says the sources do not answer. Matching text is fragile: a new wording
# shows up as a failed "declined" check, and is added here after reading the answer.
DECLINE = re.compile(
    r"sources? (?:do|does) not (?:answer|provide|contain|mention)"
    r"|(?:neither|none of the) sources? (?:provides?|contains?|mentions?|answers?)"
    r"|(?:not|no information) (?:answered|mentioned|provided) in the sources"
    r"|no information (?:in|from) the (?:provided )?sources?",
    re.IGNORECASE,
)


@dataclass
class Result:
    question: str
    answerable: bool
    answer: str = ""
    rank: int | None = None  # rank at which the expected pages were found
    cited_pages: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    error: str = ""

    @property
    def passed(self) -> bool:
        return not self.error and all(self.checks.values())


def ask(url: str, question: str, top_k: int) -> dict:
    request = urllib.request.Request(
        f"{url}/ask",
        data=json.dumps({"question": question, "top_k": top_k}).encode(),
        headers={"content-type": "application/json"},
    )
    # Long timeout: on a CPU-only machine one answer can take minutes.
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def page_labels(pages: str) -> set[str]:
    """Page labels in a citation: "7-12", or "7-12 to 7-13" in the plain version."""
    return set(pages.split(" to "))


def score(entry: dict, response: dict) -> Result:
    answer = response["answer"]
    citations = response["citations"]
    result = Result(entry["question"], entry["answerable"], answer=answer)

    refs = {int(n) for group in CITATION.findall(answer) for n in group.split(",")}
    numbers = {c["number"] for c in citations}
    cited = [c for c in citations if c["number"] in refs]
    result.cited_pages = [c["pages"] for c in cited]

    if entry["answerable"]:
        expected = set(entry["pages"])
        # Rank of the first source on each expected page.
        found = {}
        for c in citations:
            for page in page_labels(c["pages"]) & expected:
                found.setdefault(page, c["number"])
        if entry.get("all_pages"):
            result.rank = max(found.values()) if found.keys() == expected else None
        else:
            result.rank = min(found.values(), default=None)
        result.checks["retrieved"] = result.rank is not None
        result.checks["answered"] = not DECLINE.search(answer)
        result.checks["cited"] = any(page_labels(c["pages"]) & expected for c in cited)
    else:
        result.checks["declined"] = bool(DECLINE.search(answer)) and not refs

    result.checks["valid refs"] = refs <= numbers
    result.checks["flags"] = {c["number"] for c in citations if c["cited"]} == refs & numbers
    return result


def run(url: str, top_k: int, verbose: bool) -> list[Result]:
    entries = tomllib.loads(QUESTIONS.read_text())["question"]
    results = []
    for i, entry in enumerate(entries, 1):
        print(f"[{i}/{len(entries)}] {entry['question']}", flush=True)
        try:
            result = score(entry, ask(url, entry["question"], top_k))
        except (urllib.error.URLError, TimeoutError) as e:
            result = Result(entry["question"], entry["answerable"], error=str(e))
        results.append(result)
        print_result(result, verbose)
    return results


def print_result(r: Result, verbose: bool) -> None:
    if r.error:
        print(f"      ERROR  {r.error}\n")
        return
    status = "PASS" if r.passed else "FAIL"
    checks = "  ".join(f"{name} {'ok' if ok else 'NO'}" for name, ok in r.checks.items())
    rank = f"  rank {r.rank}" if r.rank else ""
    print(f"      {status}  {checks}{rank}  cites {r.cited_pages or '-'}")
    if verbose or not r.passed:
        print(f"      answer: {' '.join(r.answer.split())}")
    print()


def summary(results: list[Result]) -> tuple[str, str]:
    """Return (one-line summary, Markdown report)."""
    answerable = [r for r in results if r.answerable]
    hits = sum(1 for r in answerable if r.rank)
    passed = sum(1 for r in results if r.passed)
    line = (
        f"{passed}/{len(results)} questions passed. "
        f"Retrieval hit rate {hits}/{len(answerable)} answerable questions."
    )

    rows = ["| Result | Question | Checks | Rank | Cites |", "|---|---|---|---|---|"]
    for r in results:
        if r.error:
            rows.append(f"| ⚠️ error | {r.question} | {r.error} | | |")
            continue
        checks = ", ".join(f"{n} {'✅' if ok else '❌'}" for n, ok in r.checks.items())
        rows.append(
            f"| {'✅' if r.passed else '❌'} | {r.question} | {checks} "
            f"| {r.rank or '-'} | {', '.join(r.cited_pages) or '-'} |"
        )
    answers = "\n\n".join(f"**{r.question}**\n\n> {' '.join(r.answer.split())}" for r in results)
    markdown = (
        f"## Evals\n\n{line}\n\n" + "\n".join(rows)
        + f"\n\n<details><summary>Answers</summary>\n\n{answers}\n\n</details>\n"
    )
    return line, markdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://localhost:8001", help="service base URL")
    parser.add_argument("--top-k", type=int, default=5, help="sources per question")
    parser.add_argument("--verbose", "-v", action="store_true", help="print every answer")
    args = parser.parse_args()

    results = run(args.url.rstrip("/"), args.top_k, args.verbose)
    line, markdown = summary(results)
    print(line)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a") as f:
            f.write(markdown)
    sys.exit(0 if all(r.passed for r in results) else 1)


if __name__ == "__main__":
    main()
