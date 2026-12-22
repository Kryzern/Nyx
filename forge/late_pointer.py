"""Second-look modules of their own.

Phase 9 shares every question-side module between the first look and the close-ups, so training one stage
moves the other. Here the close-ups get a copy. It starts identical, so step 0 is the phase 9 pointer, and the
first look, its proposals and its speed can never change. Proposals only: nothing here sends input.
"""
from contextlib import contextmanager
import copy

from eye_pointer import EyePointer


class LatePointer(EyePointer):
    near = False

    def split(self):
        """Give the close-ups their own copy of the modules as they are now."""
        self.late = dict(new=copy.deepcopy(self.new),probes=copy.deepcopy(self.net.probes),
                         spatial=copy.deepcopy(self.net.spatial))
        return self

    def forget(self):
        self.near = False
        super().forget()

    def zoom(self,*args,**kwargs):
        out = super().zoom(*args,**kwargs)
        self.near = True
        return out

    @contextmanager
    def _stage(self):
        if not self.near:
            yield
            return
        first = self.new,self.net.probes,self.net.spatial
        self.new,self.net.probes,self.net.spatial = (self.late[k] for k in ("new","probes","spatial"))
        try:
            yield
        finally:
            self.new,self.net.probes,self.net.spatial = first

    def logits(self,*args,**kwargs):
        with self._stage():
            return super().logits(*args,**kwargs)

    def many(self,*args,**kwargs):
        with self._stage():
            return super().many(*args,**kwargs)
