import unittest
from scripts.battery_models.a123_clock import canonicalize


def row(t,current='1',status='TABLE'):
    return {'Prog Time':f'00:00:{t:02d}', 'Time Stamp':f'1/1/2020 12:00:{t:02d} AM',
            'Current':current,'Status':status}


class SourceClock(unittest.TestCase):
    def test_exact_duplicates_and_local_order(self):
        rows=[row(0),row(2),row(1),row(2),row(3)]
        result,audit=canonicalize(rows)
        self.assertEqual(result,[row(t) for t in range(4)])
        self.assertEqual(audit['exact_duplicate_rows_removed'],1)
        self.assertEqual(audit['reordered_segments'],1)
        self.assertEqual(rows[1],row(2))

    def test_backward_copy_is_counted_before_removal(self):
        result,audit=canonicalize([row(0),row(1),row(2),row(1),row(2),row(3)])
        self.assertEqual(result,[row(t) for t in range(4)])
        self.assertEqual(audit['original_backward_intervals'],1)
        self.assertEqual(audit['backward_intervals_after_dedup'],0)

    def test_different_values_not_removed_and_barriers_retained(self):
        rows=[row(0),row(1),row(1,'2'),row(2,status='ERR'),row(0),row(1)]
        result,audit=canonicalize(rows)
        self.assertEqual(result,rows)
        self.assertEqual(audit['exact_duplicate_rows_removed'],0)

    def test_reset_or_disagreeing_clock_rejected(self):
        with self.assertRaisesRegex(ValueError,'Large source clock reset'):
            canonicalize([row(10),row(0)])
        bad=row(1);bad['Time Stamp']=row(4)['Time Stamp']
        with self.assertRaisesRegex(ValueError,'clocks disagree'):
            canonicalize([row(0),row(2),bad])
