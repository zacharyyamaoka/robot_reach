"""Proposal 5's test: every ```python block in docs/*.md is a doctest (Sybil, stock pytest plugin). The printed
output on the page IS the assertion, so a page whose numbers drift goes red. Blocks on a page share one namespace."""

from doctest import ELLIPSIS, NORMALIZE_WHITESPACE

from sybil import Sybil
from sybil.parsers.markdown import PythonCodeBlockParser

pytest_collect_file = Sybil(parsers=[PythonCodeBlockParser(doctest_optionflags=ELLIPSIS | NORMALIZE_WHITESPACE)],
                            patterns=["docs/*.md"]).pytest()
