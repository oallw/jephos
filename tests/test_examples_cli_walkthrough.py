"""Pins that examples/dependency_fixes_probe.json (referenced from the
README as an example of what a probe file looks like) asks byte-for-byte
the same question as examples/dependency_fixes.py's inline Probe.
"""

from pathlib import Path

from examples.dependency_fixes import FALSE_CRITERIA, QUESTION, TRUE_CRITERIA
from jephos.probe_io import Probe, load_probe
from jephos.schema import noul

PROBE_PATH = Path(__file__).parent.parent / "examples" / "dependency_fixes_probe.json"


def test_dependency_fixes_probe_file_matches_the_example_scripts_probe():
    loaded = load_probe(PROBE_PATH)
    direct = Probe(name="dependency_fix_is_safe", version=1, question=noul(QUESTION, true=TRUE_CRITERIA, false=FALSE_CRITERIA))
    assert loaded.digest == direct.digest
    assert (loaded.name, loaded.version) == (direct.name, direct.version)
