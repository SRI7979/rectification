"""Independent invariants for development-only temporal interventions."""
import unittest
import torch
from temporal_core import codec, decode_sketch, encode_sketch, feedback, grouped
from temporal_trace import assignments, replay, remote_layers, grouping_control
from temporal_live import Live
from method import State, Arm


class TemporalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        g = torch.Generator().manual_seed(70)
        self.val = torch.randn(12,7,8,128,generator=g).bfloat16()
        self.ids = torch.rand(12,7,64,generator=g).topk(8,-1).indices.to(torch.uint8)
        self.trace = dict(values=self.val,ids=self.ids,tokens=torch.arange(7))
        self.layers = remote_layers(self.trace,8)

    def test_fixed_owners(self):
        near, far = (assignments(self.layers,s) for s in ("near","far"))
        counts = []
        for ownership in (near,far):
            allkeys = []
            for (rows,_,y), owners in zip(self.layers,ownership):
                keys = owners+1000*rows
                self.assertEqual(keys.unique().numel(),len(y))
                allkeys.extend(keys.tolist())
            counts.append(sorted(__import__("collections").Counter(allkeys).values()))
        self.assertEqual(counts[0],counts[1])
        self.assertEqual(max(counts[0]),2)

    def test_partial_and_age_identity(self):
        for rule,gain in (("constant",1.),("constant",.75),("age",.75),("scale",.75)):
            for store in ("fp32","bf16"):
                r = replay(self.layers,7,rule=rule,gain=gain,storage=store)
                self.assertLess(r["identity_rmse"],r["ordinary_accum_rmse"]*1.e-5)
                self.assertEqual(sum(r["delay_histogram"].values()),r["revisiting_sends"])
                self.assertEqual(sum(r["unused_terminal_by_layer"]),r["visited"])
        r = replay(self.layers,7,schedule="unique")
        self.assertEqual(r["sum_error_improvement"],1.)

    def test_nested_grouping(self):
        results = [grouping_control(self.trace,r) for r in (8,16,32,64)]
        self.assertTrue(all(results[0]["coarse_state_opportunities"]==r["coarse_state_opportunities"] for r in results))
        self.assertGreater(results[-1]["packets"],results[0]["packets"])

    def test_sketch(self):
        residual=torch.randn(3,2048)
        codes,scales=encode_sketch(residual)
        self.assertEqual(codes.nbytes+scales.nbytes,3*34)
        reconstructed=decode_sketch(codes,scales)
        self.assertLess((residual-reconstructed).norm(),residual.norm())
        # Wire reconstruction only requires the bytes seen by the receiver.
        code_bytes=codes.numpy().tobytes()
        scale_bytes=scales.numpy().tobytes()
        self.assertTrue(torch.equal(reconstructed,decode_sketch(torch.frombuffer(bytearray(code_bytes),dtype=torch.int8).reshape_as(codes),
                                                               torch.frombuffer(bytearray(scale_bytes),dtype=torch.float16).reshape_as(scales))))

    def test_age_matches_event_dictionary(self):
        live=Live("age",32)
        history={}
        h=self.val.shape[-1]
        for layer,(values,ids) in enumerate(zip(self.val,self.ids.long())):
            expected=torch.zeros(len(values),h)
            for token in range(len(values)):
                senders=ids[token]//2
                for owner in sorted(set(senders.tolist())):
                    source=values[token,senders==owner].float().sum(0).bfloat16().float()
                    if owner==token%32:
                        expected[token]+=source
                        continue
                    key=(token,owner)
                    previous,stamp=history.get(key,(torch.zeros_like(source),layer-1))
                    gain=.75*.8**(layer-stamp-1)
                    u=source+gain*previous
                    q=codec(u[None])[0]
                    history[key]=((u-q).bfloat16().float(),layer)
                    expected[token]+=q
            live.record(None,ids)
            self.assertTrue(torch.equal(live.combine(values,ids,64),expected.bfloat16()))

    def test_receiver_collision(self):
        y = torch.zeros(2,32)
        y[:,0] = -1.
        y[:,1] = 2.
        y[:,2] = torch.tensor([.125,-.125])
        self.assertTrue(torch.equal(codec(y)[0],codec(y)[1]))
        self.assertTrue(torch.equal(y.amin(1),torch.full((2,),-1.)))
        self.assertTrue(torch.equal(y.amax(1),torch.full((2,),2.)))
        self.assertEqual(float((y[0]-y[1]).norm()),.25)

    def test_constant_exactly_matches_v1(self):
        for name,method in (("constant","rect"),("ordinary","plain"),("grouped","grouped")):
            state = Live(name,32)
            v1=State(Arm(method,bits=0 if name=="grouped" else 2,codec="affine",gain=.75,storage="bf16",ranks=32),
                     torch.ones(1,7,dtype=torch.bool))
            for val,ids in zip(self.val,self.ids.long()):
                v1.record(None,ids);state.record(None,ids)
                self.assertTrue(torch.equal(v1.combine(val,ids,64),state.combine(val,ids,64)))
        a = feedback("age",torch.arange(1,5),torch.empty(4,16),torch.empty(4))
        self.assertTrue(torch.allclose(a,torch.tensor([.75,.6,.48,.384])))
        fresh1,fresh2=Live("age"),Live("constant")
        for x in (fresh1,fresh2):
            x.record(None,self.ids[0])
        first = lambda x:x.combine(self.val[0],self.ids[0].long(),64)
        self.assertTrue(torch.equal(first(fresh1),first(fresh2)))


if __name__ == "__main__":
    unittest.main()
