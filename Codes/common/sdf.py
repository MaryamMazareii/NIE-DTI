"""Read the property block of an SDF file, without a chemistry toolkit.

DCGAT's DrugBank preprocessing opens `structures.sdf` through OpenBabel:

    for mol in pybel.readfile('sdf', path + 'structures.sdf'):
        ID, structure = mol.data['DATABASE_ID'], mol.data['SMILES']

so of the whole file - 2,588 molecules, coordinates, bond blocks, InChI,
sixty-odd JCHEM_* descriptors - exactly two text fields are used, and no
chemistry is done on the molecule at all. OpenBabel has no pip wheel on
Windows, needs conda, and pulls a large native tree; requiring it to read two
strings is a poor trade, and it is the reason every DrugBank run failed until
now.

The SDF property block is a documented text format: after the connection
table, each property is a line `> <NAME>`, then its value on the following
line(s), then a blank line; `$$$$` ends the record. That is what this reads.
Values that span several lines are joined with newlines, as OpenBabel does.

This does not parse structures. Anything needing atoms and bonds - our ECFP
fingerprints, for instance - goes through RDKit (see fingerprints.py). Nothing
here is a substitute for a chemistry toolkit; it is a text reader for a text
field.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator

_END_RECORD = "$$$$"


def read_records(path) -> Iterator[Dict[str, str]]:
    """Yield one dict of properties per molecule, in file order.

    Records with no properties are yielded as empty dicts rather than skipped,
    so positions match the file. Reads line by line: the DrugBank file is
    17 MB, but nothing here needs it in memory at once.
    """
    path = Path(path)
    props: Dict[str, str] = {}
    key: str | None = None
    value: list[str] = []

    def flush():
        nonlocal key, value
        if key is not None:
            props[key] = "\n".join(value).strip()
        key, value = None, []

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n").rstrip("\r")
            if line.startswith(_END_RECORD):
                flush()
                yield props
                props = {}
                continue
            if line.startswith("> <") and ">" in line[3:]:
                # `> <NAME>` - sometimes with a trailing field index, e.g.
                # `> <NAME> (1)`, which is part of the header, not the name
                flush()
                key = line[3:line.index(">", 3)]
                continue
            if key is None:
                continue          # connection table, counts line, header
            if line == "":
                flush()           # blank line ends the value
                continue
            value.append(line)

    flush()
    if props:                     # a final record with no closing $$$$
        yield props


class Molecule:
    """The one attribute DCGAT's DrugBank path uses: `.data`."""

    __slots__ = ("data",)

    def __init__(self, data: Dict[str, str]):
        self.data = data

    def __repr__(self):
        return f"Molecule({self.data.get('DATABASE_ID', '?')})"


def readfile(fmt: str, filename) -> Iterator[Molecule]:
    """`pybel.readfile`-compatible reader, for the SDF property block only."""
    if fmt != "sdf":
        raise ValueError(
            f"this reader handles 'sdf' only, not {fmt!r}. Install OpenBabel "
            f"(conda install -c conda-forge openbabel) for other formats.")
    for props in read_records(filename):
        yield Molecule(props)
