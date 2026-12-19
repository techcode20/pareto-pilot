"""Synthetic, deterministic support-ticket dataset for the urgency-classification task."""
import json, pathlib, random

random.seed(11)
PRODUCTS = ["Orbit", "Nimbus", "Atlas", "Pulse", "Harbor"]
NAMES = ["Maya", "Chen", "Ravi", "Olu", "Sofia", "Liam", "Aiko", "Noah"]
PLANS = ["Free", "Pro", "Business", "Enterprise"]
BANK = {
    "critical": ["Production is down for all of our customers.", "We are losing data: records written to {p} disappear a minute later.",
                 "Unknown logins on several admin accounts, possible security breach.", "Payments are failing for every customer since this morning.",
                 "{p} is completely unreachable and our whole company is blocked."],
    "high": ["I cannot log in to my account and I have a client deadline today.", "Checkout fails for some of our customers when they use {p}.",
             "The {p} sync stopped working for our whole team.", "Invoices from {p} are showing wrong totals for several accounts.",
             "Password reset emails never arrive, so my team is locked out."],
    "medium": ["The {p} dashboard takes about 20 seconds to load.", "One user on our team cannot see the reports tab.",
               "Export to CSV sometimes misses a column.", "Email notifications from {p} arrive an hour late.",
               "The mobile app shows an old profile picture after I change it."],
    "low": ["How do I switch {p} to dark mode?", "There is a typo on your pricing page.", "Could you add a keyboard shortcut for search?",
            "Where can I find the API documentation for {p}?", "Is it possible to rename a workspace? Just curious."],
}
LEAD = ["", "", "Hi team, ", "URGENT!!! ", "ASAP please. ", "Hello, ", "Quick question: ", "Need this fixed now! "]
TAIL = ["", "", " Thanks!", " Please advise.", " Any update would help."]

def make(i, label):
    body = random.choice(BANK[label]).format(p=random.choice(PRODUCTS))
    text = f"{random.choice(LEAD)}{body}{random.choice(TAIL)}\nCustomer: {random.choice(NAMES)} | Plan: {random.choice(PLANS)}"
    return {"id": i, "text": text.strip(), "label": {"urgency": label}}

if __name__ == "__main__":
    labels = (["critical", "high", "medium", "low"] * 25)
    random.shuffle(labels)
    out = pathlib.Path(__file__).resolve().parent.parent / "data" / "tickets.jsonl"
    with open(out, "w") as f:
        for i, lab in enumerate(labels):
            f.write(json.dumps(make(i, lab)) + "\n")
    print("wrote", out)
