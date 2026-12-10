"""Explicit stream ownership and validity for generated history."""
class GeneratedHistory:
    def __init__(self):
        self.clear()

    def clear(self):
        self.key=None;self.frame=None;self.time=None;self.value=None

    def get(self,key,frame,timestamp,valid=True):
        usable=(valid and self.key==key and self.frame is not None and frame==self.frame+1
                and self.time is not None and abs(timestamp-self.time-1/30)<1e-4)
        if not usable:self.clear()
        return self.value

    def put(self,key,frame,timestamp,value):
        self.key=key;self.frame=frame;self.time=timestamp;self.value=value
