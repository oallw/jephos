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

## Command line

```
pip install "jephos[cli]"
export TYPESAFE_API_KEY=...
```

`filter` takes a question, the way `grep` takes a pattern:

```bash
$ cat > tickets.txt <<EOF
customer says billing is broken
customer says app crashes on login
customer wants a refund for a duplicate charge
EOF

$ jephos filter "does this need billing team attention?" tickets.txt
{"item": "customer says billing is broken", "kept": true, "noul": 0.75}
{"item": "customer says app crashes on login", "kept": false, "noul": 0.11}
{"item": "customer wants a refund for a duplicate charge", "kept": true, "noul": 0.92}
1 request(s), 0 cache hit(s), 3 judgment(s), 359 in / 55 out tokens, 0.57s
```

`label` takes a question plus its named outcomes:

```bash
$ jephos label "which team should handle this?" \
    --outcome billing="payment, invoice, or refund questions" \
    --outcome technical="bugs, errors, or something not working as expected" \
    tickets.txt
{"confidence": 0.41, "item": "customer says billing is broken", "outcome": "billing"}
{"confidence": 1.0, "item": "customer says app crashes on login", "outcome": "technical"}
{"confidence": 1.0, "item": "customer wants a refund for a duplicate charge", "outcome": "billing"}
1 request(s), 0 cache hit(s), 3 judgment(s), 503 in / 90 out tokens, 0.57s
```

`cat tickets.txt | jephos filter "..."` reads the same way from stdin. Stdout carries results only — the trailing `N request(s), ...` line goes to stderr, so it's always safe to pipe stdout straight into `jq` or another tool without redirecting anything away.

`filter --grep` drops the JSON and the summary both, printing only the kept items' own text — proper `grep` compatibility, for piping straight into whatever a real grep result would feed:

```bash
$ jephos filter "does this need billing team attention?" tickets.txt --threshold 0.9 --grep
customer wants a refund for a duplicate charge
```

`--true`/`--false` add criteria to `filter`'s question inline; `--outcome`'s descriptions do the same job for `label`, and are optional — `--outcome billing` with no `=DESCRIPTION` works when the name speaks for itself. `--probe some.json` swaps the inline question for one worth naming, versioning, and reviewing on its own — see [`examples/dependency_fixes_probe.json`](examples/dependency_fixes_probe.json) for what one looks like. `jephos filter --help` and `jephos label --help` list every flag.
