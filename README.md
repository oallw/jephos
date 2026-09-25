# jephos

**Patterns for building with [TypeSafe's Jev](https://docs.typesafe.ai).**

_Early work in progress_

Jev answers one small judgment in ~100ms for about $0.00004. Most real problems need thousands of them, and the interesting part is what you do with the answers: packing judgments into few requests, caching them against a pinned model version, and turning noisy per-item answers into a structure you can act on.

jephos names those patterns and implements them:

|            |                                                                                                  |
|------------|--------------------------------------------------------------------------------------------------|
| [`filter`](jephos/primitives/filter.py)  | keep the items that match |
| [`label`](jephos/primitives/label.py)    | route each item to an outcome — Score levels *are* the outcomes, so there's no threshold to tune |
| `rank`     | put items in order, by one Choice over N or by pairwise tournament |
| `group`    | partition items into classes you didn't know in advance |
| `match`    | line up two sets against each other |
| `minimize` | shrink a misbehaving input to the part that actually decides it |
| `search`   | walk a tree to the right leaf |

Each one handles the parts that are tedious to get right every time: request packing, caching keyed on the resolved model version so a version bump gives you a dirty set instead of silent staleness, resuming a run that died at 80%, and reporting where the structure it built is untrustworthy.
