"""Links the exam people's scans into a folder of their own, so that nobody from the training pool can slip in.

python exam_people.py people_nlst.csv DATA EXAM

The training pool is the first 256 usable people of the exam-train part. The exam is everyone after them, 248 people.
"""
import os
import sys

import pandas as pd

from train import part

if __name__ == "__main__":
    people, data, out = sys.argv[1:4]
    table, info = pd.read_csv(people), pd.read_csv(f"{data}/info.csv")
    table = table[table.person.isin(info[info.ok == 1].person)]
    pool, exam = part(table, "exam-train:0:256"), part(table, "exam-train:256:512")
    assert not set(pool) & set(exam)
    os.makedirs(out, exist_ok=True)
    for person in exam:
        for scan in ("0soft", "1"):
            link = f"{out}/{person}_{scan}.npy"
            if not os.path.lexists(link):
                os.symlink(os.path.abspath(f"{data}/vol/{person}_{scan}.npy"), link)
    print(len(pool), "people in the training pool,", len(exam), "in the exam")
