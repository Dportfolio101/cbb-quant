"""Odds conversion and no-push moneyline EV arithmetic."""
def american_to_decimal(odds):
    odds=float(odds)
    if odds==0: raise ValueError("American odds cannot be zero.")
    return 1+(odds/100 if odds>0 else 100/abs(odds))
def decimal_to_american(decimal_odds):
    d=float(decimal_odds)
    if d<=1: raise ValueError("Decimal odds must exceed 1.")
    return (d-1)*100 if d>=2 else -100/(d-1)
def implied_probability(american_odds): return 1/american_to_decimal(american_odds)
def moneyline_ev(probability,american_odds,stake=100):
    p,s=float(probability),float(stake)
    if not 0<=p<=1 or s<=0: raise ValueError("Probability must be 0..1 and stake positive.")
    profit=s*(american_to_decimal(american_odds)-1)
    ev=p*profit-(1-p)*s
    return {"ev":ev,"roi":ev/s,"break_even_probability":implied_probability(american_odds)}
