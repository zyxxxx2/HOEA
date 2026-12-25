"""Monotone declared polynomial tariff, not a physical FLOPs upper bound."""
from .runtime import amount
class LengthCost:
    def __init__(self, spec):
        self.c = tuple(amount(spec['coefficients'][k]) for k in ('fixed','input','input_squared','decode','decode_context'))
        self.nmax = spec['max_input_tokens']
        self.nmin = spec['min_input_tokens']
        self.omax = spec['max_output_tokens']
        if any(type(x) is not int for x in (self.nmin,self.nmax,self.omax)) or not 1<=self.nmin<=self.nmax or self.omax<1:
            raise ValueError('invalid calibration domain')
    def charge(self,n,o):
        if type(n) is not int or type(o) is not int or not self.nmin<=n<=self.nmax or not 1<=o<=self.omax:
            raise ValueError('outside calibrated domain or unknown/zero output usage')
        a,b,c,d,e=self.c
        return a+b*n+c*n*n+d*(o-1)+e*((o-1)*n+o*(o-1)//2)
