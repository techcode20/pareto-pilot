"""Synthetic, deterministic short-answer QA dataset (answer must be copied from the context)."""
import json, pathlib, random

random.seed(23)
NAMES = ["Maya", "Chen", "Ravi", "Olu", "Sofia", "Liam", "Aiko", "Noah", "Zara", "Mateo"]
CITIES = ["Lisbon", "Toronto", "Nairobi", "Osaka", "Bogota", "Oslo", "Cairo", "Lima"]
JOBS = ["nurse", "architect", "teacher", "chef", "pilot", "plumber", "designer", "engineer"]
KINDS = ["city", "job", "year", "who"]

def make(i, kind):
    a, b = random.sample(NAMES, 2); c1, c2 = random.sample(CITIES, 2); j1, j2 = random.sample(JOBS, 2)
    y1, y2 = random.sample(range(2008, 2024), 2)
    facts = [f"{a} lives in {c1} and works as a {j1}.", f"{b} lives in {c2} and works as a {j2}.",
             f"{a} moved there in {y1}.", f"{b} moved there in {y2}."]
    random.shuffle(facts[:2]); order = random.sample(range(4), 4) if random.random() < 0.3 else [0, 1, 2, 3]
    ctx = " ".join(facts[k] for k in order)
    who, city, job, year = random.choice([(a, c1, j1, y1), (b, c2, j2, y2)])
    q, ans = {"city": (f"Where does {who} live?", city), "job": (f"What is {who}'s job?", job),
              "year": (f"In which year did {who} move?", str(year)), "who": (f"Who lives in {city}?", who)}[kind]
    return {"id": i, "kind": kind, "text": f"Context: {ctx}\nQuestion: {q}", "label": {"answer": ans}}

if __name__ == "__main__":
    kinds = KINDS * 25; random.shuffle(kinds)
    out = pathlib.Path(__file__).resolve().parent.parent / "data" / "qa.jsonl"
    with open(out, "w") as f:
        for i, k in enumerate(kinds): f.write(json.dumps(make(i, k)) + "\n")
    print("wrote", out)
