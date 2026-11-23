"""Offline checks for source validation, caching and multi-sheet CSV export."""

import csv
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from openpyxl import Workbook
from src.data.download import export_workbook, obtain, validate_csv


class DownloadTests(unittest.TestCase):
    def test_rejects_error_pages_and_empty_csv(self):
        for content in (b"<html>Error</html>", b"Date,Temp\n"):
            with self.subTest(content=content), self.assertRaises(ValueError):
                validate_csv(content)
        with self.assertRaises(ValueError):
            validate_csv(b"Date,Temp\n2024-01-01,2\n", "Date/Time (LST)")

    def test_exports_all_sheets_and_preserves_dates_and_quoted_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "archive.xlsx"
            book = Workbook()
            first = book.active
            first.title = "January"
            first.append(["Date", "Location"])
            first.append([datetime(2024, 1, 1), "King, West"])
            first.append([None, None])
            second = book.create_sheet("February")
            second.append(["Date", "Location"])
            second.append([datetime(2024, 2, 1), "Queen"])
            book.save(path)
            outputs = export_workbook(path)
            self.assertEqual(len(outputs), 2)
            self.assertEqual([row[1] for row in outputs], [1, 1])
            with outputs[0][0].open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows, [{"Date": "2024-01-01 00:00:00", "Location": "King, West"}])

    def test_cache_reuse_and_invalid_response_does_not_replace_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.csv"
            original = b"Date,Temp\n2024-01-01,2\n"
            path.write_bytes(original)
            with patch("src.data.download.fetch") as fetch:
                self.assertEqual(obtain(path, "https://example.org", False, validate_csv), original)
                fetch.assert_not_called()
                fetch.return_value = b"<html>Unavailable</html>"
                with self.assertRaises(ValueError):
                    obtain(path, "https://example.org", True, validate_csv)
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
