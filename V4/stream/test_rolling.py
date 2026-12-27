"""CPU tests for reset, ordering, packet identity and delivery boundaries."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from . import rolling
from .history import Prefix,fingerprint

class BankTest(unittest.TestCase):
    def setUp(self):
        self.bank=rolling.Bank(None)
        self.ids=np.array([i+j for i in (0,10,20,30) for j in (0,2,4,6)])
        self.times=self.ids*.05
        self.K=np.array([[330.,0.,223.5],[0.,330.,127.5],[0.,0.,1.]])
        self.pixels=np.zeros((4,256,448,3),np.uint8)

    def test_exact_packet(self):
        def sig():
            return rolling.group_signature('s',self.pixels,self.ids[:4],self.times[:4],self.K)
        a=sig()
        self.pixels[0,0,0,0]=1
        self.assertNotEqual(a,sig())
        self.pixels.fill(0)
        self.K[0,2]+=.001
        self.assertNotEqual(a,sig())
        self.times[2]+=1
        with self.assertRaises(ValueError):sig()

    def test_replay_cut_gap_and_route(self):
        for key,offset,fx in [('a',10,330),('a',0,330),('a',20,330),('b',10,330),('a',10,331)]:
            self.bank.reset()
            self.bank.begin('a',self.ids,self.times,self.K)
            self.bank.keep('g',object())
            k=self.K.copy()
            k[0,0]=fx
            self.bank.begin(key,self.ids+offset,self.times+.05*offset,k)
            self.assertEqual(bool(self.bank.cache),(key,offset,fx)==('a',10,330))

    def test_bounded_and_invalid(self):
        for i in range(5):self.bank.keep(i,None)
        self.assertEqual(list(self.bank.cache),[1,2,3,4])
        self.ids[7]+=1
        with self.assertRaises(ValueError):
            self.bank.begin('a',self.ids,self.times,self.K)
        self.assertIsNone(self.bank.session)
        self.assertFalse(self.bank.cache)

    def test_order(self):
        p=Prefix()
        vals=[fingerprint(self.pixels[i],self.times[i],'a',330) for i in range(2)]
        for i,t in enumerate(vals):p.add(0,i,t,{'features':i})
        with self.assertRaises(ValueError):p.take(0,1,vals[1])
        with self.assertRaises(ValueError):p.take(0,0,vals[1])
        self.assertEqual(p.take(0,0,vals[0])['features'],0)
        with self.assertRaises(ValueError):p.take(0,0,vals[0])
        self.assertEqual(p.take(0,1,vals[1])['features'],1)

    def test_no_emit_on_mismatch(self):
        model=SimpleNamespace(cases={'test':'ds-test'})
        bank=rolling.Bank(model)
        emitted=[]
        obs=dict(rgb=self.pixels,ids=self.ids,times=self.times,K=self.K)
        hist=SimpleNamespace(key='test')
        graph=SimpleNamespace(run=lambda *a:dict(features=0))
        rec=dict(key='test',source='ds-test',anchor=36,route='r',folder='f',video_sha256='s')
        def simulate(model,key,pre,emit):
            rolling.drive._observed('ds-test')
            graph.run(3,self.pixels[-1]+1,330)
            emit(1,object())
        with patch.object(rolling,'slots',return_value={(448,True):graph}), \
             patch.object(rolling.drive,'replay_cases',return_value=[rec]), \
             patch.object(rolling.drive,'_observed',return_value=(obs,hist,None)), \
             patch.object(bank,'prepare',return_value=SimpleNamespace(final=self.times[-1])), \
             patch.dict('sys.modules',{'V4.stream.engine':SimpleNamespace(forecast=simulate)}):
            bank.keep(0,object())
            with self.assertRaisesRegex(ValueError,'different cutoff'):
                bank.predict('test',lambda *a:emitted.append(a))
        self.assertFalse(emitted)
        self.assertFalse(bank.cache)
