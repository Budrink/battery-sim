import unittest
from datetime import datetime,timezone
from scripts.battery_models.source_clock import parse_start


class SourceClock(unittest.TestCase):
    def test_day_month_and_fractional_time(self):
        expected=datetime(2018,11,6,8,1,20,tzinfo=timezone.utc).timestamp()
        self.assertEqual(parse_start('06/11/2018  8:01:20.000 AM','11-06-18_08.01 sample.mat'),expected)
        self.assertEqual(parse_start('11/06/2018 8:01:20 AM','11-06-18_08.01 sample.mat'),expected)

    def test_mismatching_date_is_not_shifted(self):
        with self.assertRaises(ValueError):parse_start('06/11/2018 8:01:20 AM','11-07-18_08.01 sample.mat')


if __name__=='__main__':unittest.main()
