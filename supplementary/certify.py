"""A directed-rounding certificate; the solver is not used by the proof."""
import argparse
from decimal import Context, Decimal, ROUND_CEILING
from fractions import Fraction
from functools import lru_cache
import json
from math import comb, cos, pi
from pathlib import Path
from time import perf_counter

import numpy as np


def require(condition, message='verification precondition failed'):
    if not condition:
        raise ValueError(message)


def format_upper(x, sig=12):
    exact = Decimal.from_float(float(x))
    rounded = Context(prec=sig, rounding=ROUND_CEILING).create_decimal(exact)
    text = f'{rounded:.{sig}g}'
    if Decimal(text) < exact:
        text = str(rounded)
    require(Decimal(text) >= exact and (x >= 0 or Decimal(text) < 0),
            'conservative upper-bound formatting failed')
    return text


def lower(x):
    return np.nextafter(x,-np.inf)


def upper(x):
    return np.nextafter(x,np.inf)


class I:
    def __init__(self,lo,hi=None):
        self.lo = np.asarray(lo,dtype=np.float64)
        self.hi = self.lo if hi is None else np.asarray(hi,dtype=np.float64)

    @staticmethod
    def between(lo,hi):
        return I(lower(float(lo)),upper(float(hi)))

    def __add__(self,other):
        other = box(other)
        return I(lower(self.lo+other.lo),upper(self.hi+other.hi))

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi,-self.lo)

    def __sub__(self,other):
        return self + (-box(other))

    def __rsub__(self,other):
        return box(other) + (-self)

    def __mul__(self,other):
        other = box(other)
        products = [self.lo*other.lo,self.lo*other.hi,self.hi*other.lo,self.hi*other.hi]
        return I(lower(np.minimum.reduce(products)),upper(np.maximum.reduce(products)))

    __rmul__ = __mul__

    def positive_product(self,other):
        other = box(other)
        return I(np.maximum(0,lower(self.lo*other.lo)),upper(self.hi*other.hi))

    def square(self):
        a,b = self.lo*self.lo,self.hi*self.hi
        minimum = np.where((self.lo<=0)&(self.hi>=0),0,np.maximum(0,lower(np.minimum(a,b))))
        return I(minimum,upper(np.maximum(a,b)))

    def positive_power(self,integer):
        if integer == 0:
            return I(1)
        if integer == 1:
            return self
        z = self.positive_power(integer//2).square()
        return z if integer % 2 == 0 else z.positive_product(self)

    def reciprocal(self):
        require(bool(np.all(self.lo>0)), 'nonpositive interval in reciprocal')
        return I(lower(1/self.hi),upper(1/self.lo))

    def sqrt(self):
        require(bool(np.all(self.lo>=0)), 'negative interval in sqrt')
        return I(np.maximum(0,lower(np.sqrt(self.lo))),upper(np.sqrt(self.hi)))

    def absmax(self):
        return I(np.maximum(abs(self.lo),abs(self.hi)))

    def extend(self,index):
        return I(self.lo[index],self.hi[index])


def box(x):
    return x if isinstance(x,I) else I(x)


def sum_upper(x):
    # n < 2**20. 2**-30 exceeds the standard binary64 gamma_n bound,
    # including the additions used to compute the sum of absolute values.
    require(x.size < 2**20 and bool(np.all(np.isfinite(x))), 'invalid array size or nonfinite term in sum_upper')
    abs_bound = upper(np.sum(np.abs(x))*(1+2**-30)+2**-999)
    return upper(np.sum(x)+upper(2**-31*abs_bound+2**-999))


def rational_product(x,y):
    products = [v*w for v in x for w in y]
    return min(products),max(products)


def _dyadic_outward(lo, hi, bits):
    lo_n = (lo.numerator << bits) // lo.denominator
    hi_n = -((-hi.numerator << bits) // hi.denominator)
    return Fraction(lo_n, 1 << bits), Fraction(hi_n, 1 << bits)


def legendre_interval(order,z):
    one = (Fraction(1),Fraction(1))
    before,current = one,z
    cap_bits = order > 64
    bits = 2 * order + 128
    for i in range(2,order+1):
        p,q = rational_product(z,current)
        before,current = current,(((2*i-1)*p-(i-1)*before[1])/i,
                                  ((2*i-1)*q-(i-1)*before[0])/i)
        if cap_bits:
            current = _dyadic_outward(current[0], current[1], bits)
    return current


def legendre_sign(order,x):
    k,d = x.numerator,x.denominator
    prev,cur = 1,k
    for j in range(2,order+1):
        prev,cur = cur,(2*j-1)*k*cur-(j-1)**2*d*d*prev
    return (cur>0)-(cur<0)


def legendre_point_enclosure(order, x):
    bits = 2 * order + 80
    one = (Fraction(1), Fraction(1))
    z = (x, x)
    before, current = one, z
    for i in range(2, order + 1):
        p, q = z[0] * current[0], z[1] * current[1]
        lo_i = ((2 * i - 1) * min(p, q) - (i - 1) * before[1]) / i
        hi_i = ((2 * i - 1) * max(p, q) - (i - 1) * before[0]) / i
        before, current = current, _dyadic_outward(lo_i, hi_i, bits)
    return current


@lru_cache
def gauss_intervals(order):
    require(type(order) is int and order>=4 and order%2==0, 'order must be an even integer >= 4')
    if order <= 64:
        grid = [Fraction(i,2048) for i in range(-2048,2049)]
    else:
        scale = 1 << 24
        pos = [Fraction(round(cos((k - 0.75) * pi / (order + 0.5)) * scale), scale)
               for k in range(order // 2, 1, -1)] + [Fraction(1)]
        grid = [-x for x in pos[::-1]] + [Fraction(0)] + pos
        require(all(l < u for l, u in zip(grid, grid[1:])), 'nonmonotonic root-isolation grid')
    signs = [legendre_sign(order,x) for x in grid]
    require(all(signs), 'grid point coincided with a Legendre root')
    brackets = [(l,u,sign) for l,u,sign,next_sign in zip(grid,grid[1:],signs,signs[1:])
                if sign!=next_sign]
    require(len(brackets)==order, f'expected {order} root brackets, found {len(brackets)}')
    nodes,weights = [],[]
    for lo,hi,sign in brackets:
        for _ in range(100):
            middle = (lo+hi)/2
            mid_sign = legendre_sign(order,middle)
            require(mid_sign!=0, 'bisection midpoint coincided with a Legendre root')
            if mid_sign==sign:
                lo=middle
            else:
                hi=middle
        if order <= 64:
            polynomial = legendre_interval(order-1,(lo,hi))
        else:
            # Since |P'_{N-1}(x)| <= N(N-1)/2 on [-1, 1], enclose around lo.
            c_lo, c_hi = legendre_point_enclosure(order - 1, lo)
            lip = Fraction(order * (order - 1), 2) * (hi - lo)
            polynomial = (c_lo - lip, c_hi + lip)
        p_lo,p_hi = rational_product(polynomial,polynomial)
        x_lo,x_hi = rational_product((lo,hi),(lo,hi))
        require(p_lo>0, 'nonpositive enclosure for P_{N-1}^2')
        nodes.append(I.between(lo,hi))
        weights.append(I.between(2*(1-x_hi)/(order**2*p_hi),2*(1-x_lo)/(order**2*p_lo)))
    return (I([v.lo for v in nodes],[v.hi for v in nodes]),
            I([v.lo for v in weights],[v.hi for v in weights]))


def read_rule(path):
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    a,b = d['a'],d['b']
    require(type(a) is int and type(b) is int and min(a,b)>=1, 'invalid integer parameters (a, b)')
    r_num,t_num=d['r_breaks_over_512'],d['t_breaks_over_32']
    require(all(type(v) is int for v in r_num+t_num), 'breakpoints must be integers')
    require(len(r_num)>=2 and len(t_num)>=2, 'at least two breakpoints required per axis')
    require(0<r_num[0]<r_num[-1]<512 and 0<t_num[0]<t_num[-1], 'breakpoints out of domain')
    require(all(v<w for nodes in (r_num,t_num) for v,w in zip(nodes,nodes[1:])), 'breakpoints must be strictly increasing')
    numerators = np.array(d['h_over_2pow22'])
    require(numerators.dtype.kind in 'iu' and numerators.shape==(len(r_num)-1,len(t_num)-1), 'invalid shift table shape or dtype')
    require(bool(np.all(np.abs(numerators)<=2**22)), 'shift magnitude exceeds 1')
    x = numerators.ravel()/2**22
    r,t = np.array(r_num)/512,np.array(t_num)/32
    rects = np.array([(l,u,v,w) for l,u in zip(r[:-1],r[1:]) for v,w in zip(t[:-1],t[1:])])
    require(bool(np.all(x >= -rects[:,0]) and np.all(x <= 1-rects[:,1])), 'shift violates convex-weight bounds')
    return a,b,x[x!=0],rects[x!=0]


def kernel_power(B,h):
    return B.positive_power(h+1).positive_product(B.sqrt())


def gauss_risk(a,b,rects,x,order):
    nodes,weights = gauss_intervals(order)
    rl,rh,tl,th = [I(v[:,None,None]) for v in rects.T]
    xr = nodes.extend((None,slice(None),None))
    xt = nodes.extend((None,None,slice(None)))
    r = (rl+rh+(rh-rl)*xr)*.5
    t = (tl+th+(th-tl)*xt)*.5
    weight = ((rh-rl)*(th-tl)*.25).positive_product(weights.extend((None,slice(None),None)))
    weight = weight.positive_product(weights.extend((None,None,slice(None))))
    tq = t.square()
    weight = weight.positive_product(tq).positive_product(2)
    weight = weight.positive_product(r.positive_power(a-1)).positive_product((1-r).positive_power(b-1))
    v1,v2 = r.positive_product(2*a),(1-r).positive_product(2*b)
    c = I(x[:,None,None])
    bias = 2*c*r+c.square()
    slope = -2*c

    def estimate(z,two_sided=False):
        s = box(z)
        t = 1-s
        t = I(np.maximum(0,t.lo),t.hi)
        B = v1.positive_product(t)+v2.positive_product(s)+tq.positive_product(s.positive_product(t))
        K = kernel_power(B,a+b).reciprocal()
        w = weight.positive_product(K)
        A = bias+slope*s
        hi = upper(A.hi * np.where(A.hi>=0,w.hi,w.lo))
        upper_val = sum_upper(hi)
        if not two_sided:
            return upper_val
        lo = lower(A.lo * np.where(A.lo>=0,w.lo,w.hi))
        return I(-sum_upper(-lo),upper_val)

    return estimate


def exact_area(a,b,rects):
    values = []
    for cell in rects:
        rl,rh,tl,th = map(lambda val: Fraction(float(val)),cell)
        factor = 2*(th**3-tl**3)/3
        weight = sum((-1)**j*comb(b-1,j)*(rh**(a+j)-rl**(a+j))/(a+j) for j in range(b))
        values.append(factor*weight)
    return I([I.between(v,v).lo for v in values],[I.between(v,v).hi for v in values])


def analytic_bounds(a,b,rects,x,order):
    h = a+b
    m = order-2
    require(m+h-1<=2*order-1, f'order {order} too small for polynomial exactness: need order >= {h-2}')
    p = h+1.5
    c = I(x)
    r = I(rects[:,:2,None])
    q = I(rects[:,None,2:]).square()
    W = exact_area(a,b,rects)
    rr = I(rects[:,0],rects[:,1])
    qq = I(rects[:,2],rects[:,3]).square()
    beta = Fraction(1)
    for j in range(m+1):
        beta *= (Fraction(p)+j)/(j+1)
    coef = I.between(beta,beta)
    ratio = Fraction(p+m+1)/(m+2)
    ratio = I.between(ratio,ratio)

    def corner_B(z):
        return 2*a*r*(1-z)+2*b*(1-r)*z+q*z*(1-z)

    def tail(z):
        z = box(z)
        corners = corner_B(z)
        low = I(corners.lo.min(axis=(1,2)),corners.hi.min(axis=(1,2)))
        high = I(corners.lo.max(axis=(1,2)),corners.hi.max(axis=(1,2)))
        center = (high+low)*.5
        lam = (high-low)*(high+low).reciprocal()
        lam = I(np.maximum(0,lam.lo),lam.hi)
        T = coef*lam.positive_power(m+1)*kernel_power(center,h).reciprocal()*(1-ratio*lam).reciprocal()
        A = (2*(rr-z)*c+c.square()).absmax()
        return sum_upper((2*W*A*T).hi)

    def curvature(lo,hi):
        z = I(lo,hi)
        bl = corner_B(I(lo))
        bu = corner_B(I(hi))
        bound_lo = np.minimum(bl.lo.min(axis=(1,2)),bu.lo.min(axis=(1,2)))
        # A convex combination bounds the linear part by its largest corner.
        # Bound z(1-z) by 1/4 or the closest endpoint to 1/2.
        ze = I(min(max(.5,lo),hi))
        b1,b2 = 2*a*rr,2*b*(1-rr)
        lin_l = b1*(1-lo)+b2*lo
        lin_u = b1*(1-hi)+b2*hi
        bound_hi = (I(np.maximum(lin_l.hi,lin_u.hi))+qq*ze*(1-ze)).hi
        B = I(bound_lo,bound_hi)
        B_inv = B.reciprocal()
        deriv = 2*b*(1-rr)-2*a*rr+qq*(1-2*z)
        A = 2*(rr-z)*c+c.square()
        # Pointwise lower bound on F'' suffices for an upper interpolation bound.
        second = (4*p*c*deriv+2*p*A*qq+p*(p+1)*A*deriv.square()*B_inv)*B_inv
        second = second*kernel_power(B,h).reciprocal()
        cap = sum_upper(-(W*second).lo)
        return max(0,cap)

    return tail,curvature


def certify(path,order,replay=False):
    start = perf_counter()
    a,b,x,rects = read_rule(path)
    estimate = gauss_risk(a,b,rects,x,order)
    tail,curvature = analytic_bounds(a,b,rects,x,order)
    points = {}
    cover = []

    def point(z):
        if z not in points:
            s = estimate(z)
            err = tail(z)
            total = upper(s+err)
            if not np.isfinite(total) or total>=0:
                raise RuntimeError(f'cannot prove negativity at {z}: {s=}, {err=}, {total=}')
            points[z] = float(total)
        return points[z]

    def interval(l,u,depth):
        yl,yu = point(l),point(u)
        remainder = I(curvature(l,u))*(I(u)-l).square()*.125
        cap = (max(yl,yu)+remainder).hi
        if np.isfinite(cap) and cap < 0:
            cover.append((l,u,float(cap)))
            return
        if depth == 25:
            raise RuntimeError(f'unresolved at {(l,u)}, {cap=}')
        m = (l+u)/2
        interval(l,m,depth+1)
        interval(m,u,depth+1)

    if replay:
        reference = json.loads(Path(path).with_suffix('.cert.json').read_text(encoding='utf-8'))
        require(isinstance(reference, dict) and order==reference.get('order'), 'certificate order mismatch')
        ref_cover = reference.get('cover')
        require(isinstance(ref_cover, list) and len(ref_cover)>0, 'empty or invalid certificate cover')
        left = 0.0
        for entry in ref_cover:
            require(isinstance(entry, (list, tuple)) and len(entry)==3, 'malformed certificate cover entry')
            l,u,saved_bound = entry
            require(left==l and l<u and u<=1 and saved_bound<0,
                    f'invalid cover subinterval {(l, u, saved_bound)} after {left}')
            interval(float(l),float(u),25)
            left=u
        require(left==1, f'incomplete cover of [0, 1]: ended at {left}')
    else:
        for i in range(32):
            interval(i/32,(i+1)/32,5)
    bound = max(v for _,_,v in cover)
    bound_str = format_upper(bound, 12)
    print(f'{a=} {b=} {order=} {len(cover)=} bound={bound_str} elapsed={perf_counter()-start:.2f}',flush=True)
    if not replay:
        Path(path).with_suffix('.cert.json').write_text(json.dumps({'order':order,'cover':cover}),encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('rule')
    p.add_argument('--order',type=int,default=24)
    p.add_argument('--replay',action='store_true')
    args = p.parse_args()
    certify(args.rule,args.order,args.replay)
