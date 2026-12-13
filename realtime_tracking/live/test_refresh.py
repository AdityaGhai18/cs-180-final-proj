import unittest
from coreml_exp12 import AvailableAfterFive


class RefreshScheduleTest(unittest.TestCase):
    def test_retry_and_minimum_gap(self):
        schedule = AvailableAfterFive()
        self.assertFalse(schedule.should_launch(4, {}, None))
        self.assertTrue(schedule.should_launch(5, {}, None))
        self.assertTrue(schedule.should_launch(6, {}, None))
        self.assertFalse(schedule.should_launch(10, {}, 6))
        self.assertTrue(schedule.should_launch(11, {}, 6))


if __name__ == '__main__':
    unittest.main()
