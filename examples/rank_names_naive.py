import itertools
import sys
import time

from dotenv import load_dotenv
from rich import print
from typesafe_sdk import Choice, TypeSafeClient

load_dotenv()


names = [
    "Jeff",
    "Hans",
    "Christian",
    "Noah",
    "Goeffrey",
    "Baptiste",
    "Nora",
    "Heinz",
    "Julia",
    "Albert",
    "Arnold",
    "Emma",
    "Clint",
    "Steven",
    "Sean",
    "Natalie",
    "Mark",
    "Quinn",
    "Xenia",
    "Amelia",
]

wins = {x: 0 for x in names}
with TypeSafeClient(model="jev-1.13.0") as client:
    combinations = list(itertools.combinations(names, 2))
    print("length:", len(combinations))
    start = time.monotonic()
    for a, b in combinations:
        r = client.system_one(
            state={"a": a, "b": b},
            questions={
                "cmp": Choice(
                    instructions="Which name sounds like it belongs to an older person?",
                    criteria={"a": None, "b": None},
                )
            },
        )
        wins[a if r.choices["cmp"].choice == "a" else b] += 1
        # print(a, b, r, wins)
    elapsed = time.monotonic() - start
    print(f"elapsed: {elapsed:.2f}s")

ranked = sorted(names, key=wins.get, reverse=True)
print(ranked)
