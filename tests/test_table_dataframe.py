import unittest

import pandas as pd

from mlop import Table


class TestTableDataFrame(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"score": [4, 8]}, index=["first", "second"])
        self.expected = {
            "table": [[4], [8]],
            "col": [{"name": "score", "dtype": "int"}],
            "row": [{"name": "first", "dtype": "int"}, {"name": "second", "dtype": "int"}],
        }

    def test_legacy_dataframe_keyword(self):
        self.assertEqual(Table(dataframe=self.frame).to_data(), self.expected)

    def test_positional_dataframe(self):
        self.assertEqual(Table(self.frame).to_data(), self.expected)

    def test_data_keyword(self):
        self.assertEqual(Table(data=self.frame).to_data(), self.expected)
