"""Regression tests for log fields supplied by the caller."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from logos.parsing.drain import Drain


class TestDrain(unittest.TestCase):
    def test_regex_names_are_not_template_positions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "requests.log"
            path.write_text("request 101 took 20\nrequest 102 took 30\n")
            for name in ("request_id", "request_1", "RequestId"):
                with self.subTest(name=name):
                    parser = Drain(indir=directory, rex={name: r"10\d"})
                    log, _, variables = parser.parse(path.name)
                    fields = variables.set_index("Name")

                    self.assertEqual(log[name].tolist(), ["101", "102"])
                    self.assertTrue(fields.at[name, "From regex"])
                    self.assertEqual(fields.at[name, "Preceding 3 tokens"], [])

                    # The duration is still a positional variable.
                    (position,) = fields.index[~fields["From regex"]]
                    self.assertEqual(log[position].tolist(), ["20", "30"])
                    self.assertEqual(
                        fields.at[position, "Preceding 3 tokens"],
                        ["request", "<*0>", "took"],
                    )
