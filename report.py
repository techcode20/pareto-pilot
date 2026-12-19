"""Print the stored benchmark results. Example: python report.py --split val"""
import sys, argparse, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.store import ResultsStore
from benchmark import print_table
ap = argparse.ArgumentParser(); ap.add_argument("--task", default="invoice_extraction"); ap.add_argument("--split", default="val")
a = ap.parse_args()
print_table(ResultsStore().fetch(a.task, a.split))
