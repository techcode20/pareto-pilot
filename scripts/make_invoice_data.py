"""Generate a synthetic, deterministic invoice dataset (no network needed)."""
import json, random, pathlib, datetime

random.seed(7)
VENDORS = ["Acme Supplies Ltd", "Bluewave Logistics", "Cedar & Pine Furniture", "Delta Print Works",
           "Evergreen Foods Co", "Falcon Tech Services", "Granite Builders", "Harbor Light Cafe",
           "Indigo Software Inc", "Juniper Stationery", "Kestrel Auto Parts", "Lumen Electric"]
MONTHS = ["January","February","March","April","May","June","July","August","September","October","November","December"]
SYMS = ["$", "Rs. ", "EUR ", "INR ", ""]

def fmt_date(d, style):
    if style == 0: return d.isoformat()
    if style == 1: return f"{MONTHS[d.month-1]} {d.day}, {d.year}"
    if style == 2: return f"{d.day:02d}/{d.month:02d}/{d.year}"
    return f"{d.day} {MONTHS[d.month-1][:3]} {d.year}"

def make(i):
    v = random.choice(VENDORS)
    inv = random.choice(["INV-", "BL-", "#", "2026/"]) + str(random.randint(1000, 99999))
    d = datetime.date(2025, 1, 1) + datetime.timedelta(days=random.randint(0, 700))
    total = round(random.uniform(15, 25000), 2)
    sym = random.choice(SYMS)
    amt = f"{sym}{total:,.2f}"
    ds = fmt_date(d, random.randint(0, 3))
    t = random.randint(0, 3)
    if t == 0:
        text = f"{v}\nInvoice No: {inv}\nDate: {ds}\nTotal Due: {amt}"
    elif t == 1:
        text = f"INVOICE {inv} issued by {v} on {ds}. Amount payable: {amt}. Thank you for your business."
    elif t == 2:
        text = f"From: {v}\nRef {inv} | {ds}\nSubtotal {sym}{total*0.9:,.2f}  Tax {sym}{total*0.1:,.2f}\nGrand Total {amt}"
    else:
        text = f"Bill from {v}. Date of issue {ds}. Document number {inv}. Please remit {amt} within 30 days."
    return {"id": i, "text": text,
            "label": {"vendor": v, "invoice_number": inv, "date": d.isoformat(), "total": f"{total:.2f}"}}

if __name__ == "__main__":
    out = pathlib.Path(__file__).resolve().parent.parent / "data" / "invoice.jsonl"
    with open(out, "w") as f:
        for i in range(100):
            f.write(json.dumps(make(i)) + "\n")
    print("wrote", out)
