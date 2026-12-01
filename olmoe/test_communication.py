import unittest

import torch

from communication import ForwardState, quantize


class CommunicationTest(unittest.TestCase):
    def test_grouping_local_bypass_and_independent_residuals(self):
        ids = torch.tensor([[4, 5, 0], [4, 5, 2]])
        values = torch.zeros(2, 3, 32, dtype=torch.bfloat16)
        values[0, :, :3] = torch.tensor([[1, .375, .25], [-.25, .125, .25], [0, .125, .0625]])
        values[1] = -values[0]
        # First two slots are on remote rank 2; last contribution is local.
        first = torch.tensor([[.75, .875, .8125], [-.75, -.875, -.8125]], dtype=torch.bfloat16)
        second = torch.tensor([[.75, .125, .0625], [-.75, -.125, -.0625]], dtype=torch.bfloat16)
        state = ForwardState("ledger", 4, 2)
        torch.testing.assert_close(state.combine(values, ids, 8)[:, :3], first)
        # An intervening layer sends to a different remote rank.
        state.combine(values, ids + torch.tensor([2, 2, 0]), 8)
        torch.testing.assert_close(state.combine(values, ids, 8)[:, :3], second)
        self.assertEqual((state.messages, state.local_messages, state.revisits), (6, 6, 2))
        for mode in ("plain", "ledger"):
            fresh = ForwardState(mode, 4, 2)
            torch.testing.assert_close(fresh.combine(values, ids, 8)[:, :3], first)
        self.assertEqual(state.ledger.nbytes, 2 * 4 * 32 * 4)

    def test_integer_levels_and_zero_groups(self):
        x = torch.cat((torch.linspace(-1, 1, 32), torch.zeros(32)))[None]
        for bits in (2, 3, 4, 8):
            limit = (1 << (bits-1)) - 1
            expected = (x * limit).round() / limit
            torch.testing.assert_close(quantize(x, bits), expected)


if __name__ == "__main__":
    unittest.main()
