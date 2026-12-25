"""交叉编码器（选句器）的声明式长度费率，不是物理上界。

与 LengthCost 的两点差异：
  * 交叉编码器输出标量分数，**没有 decode**，所以只有输入长度一个自变量。
    LengthCost.charge 要求 o>=1，无法复用。
  * 费率按 (question, sentence) **单对**计价，调用方按池内句数累加。

域下界处理（106 号预注册登记）：n < min_input_tokens 时按 charge(min) 收费。
标定的合成配对最短只能到 15 token（问题本身占满），而真实数据最短 10 token。
按下界收费是**偏贵**方向，不会出现报价低于实际（那会使 BudgetLedger 作废整个 run）。
域上界不放宽：n > max 直接拒绝，因为推理侧已按 max_length=320 截断，超出即为协议错误。
"""
from .runtime import amount


class RerankCost:
    """F(n) = c0 + c1*n + c2*n^2 原始 FLOPs，除以 reference_flops 得 token 等价。"""

    def __init__(self, spec):
        self.c = tuple(amount(x) for x in spec['coefficients'])
        if len(self.c) != 3:
            raise ValueError('rerank coefficients must be [1, n, n_squared]')
        self.nmin = spec['min_input_tokens']
        self.nmax = spec['max_input_tokens']
        self.reference = amount(spec['reference_flops'])
        if any(type(x) is not int for x in (self.nmin, self.nmax)):
            raise ValueError('calibration domain must be integral')
        if not 1 <= self.nmin <= self.nmax:
            raise ValueError('invalid calibration domain')
        if self.reference <= 0:
            raise ValueError('reference_flops must be positive')
        if spec.get('validation_status') != 'passed' or not spec.get('validation_sha256'):
            raise ValueError('rerank validation provenance required')
        # 单调性：报价随长度递增，否则同一池的报价可能低于实际
        a, b, c = self.c
        if b < 0 or c < 0:
            raise ValueError('non-monotone tariff; quote could fall below actual')

    def charge_pair(self, n):
        """单个 (question, sentence) 对的费用。n < nmin 按 nmin 收（偏贵，安全）。"""
        if type(n) is not int or n < 1:
            raise ValueError('invalid pair length')
        if n > self.nmax:
            raise ValueError('pair length above calibrated domain; '
                             'inference must truncate to max_length')
        effective = max(n, self.nmin)
        a, b, c = self.c
        return (a + b * effective + c * effective * effective) / self.reference

    def charge(self, pair_lengths):
        """一批配对的总费用；pair_lengths 为逐对长度序列。"""
        lengths = tuple(pair_lengths)
        if not lengths:
            raise ValueError('empty rerank batch has no price')
        total = amount(0)
        for n in lengths:
            total += self.charge_pair(n)
        return total
