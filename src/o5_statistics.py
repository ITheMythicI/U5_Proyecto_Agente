"""Causal statistical 1X2 models for O5-3B; no operational-model writes."""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from scipy.stats import poisson
from .o5_engine import poisson_1x2

def dixon_coles_1x2(home_rate,away_rate,rho=-.05,max_goals=8):
 h=poisson.pmf(np.arange(max_goals+1),max(home_rate,1e-6));a=poisson.pmf(np.arange(max_goals+1),max(away_rate,1e-6));g=np.outer(h,a)
 # Dixon-Coles low-score tau; clip guarantees non-negative mass.
 tau={(0,0):1-home_rate*away_rate*rho,(0,1):1+home_rate*rho,(1,0):1+away_rate*rho,(1,1):1-rho}
 for (i,j),v in tau.items(): g[i,j]*=max(v,0.)
 g/=g.sum();return np.array([np.tril(g,-1).sum(),np.trace(g),np.triu(g,1).sum()])

class PoissonStrength:
 def __init__(self,prior=1.35,home_advantage=1.1): self.prior=prior;self.home_advantage=home_advantage;self.attack=defaultdict(lambda:prior);self.defence=defaultdict(lambda:prior);self.count=defaultdict(int)
 def predict(self,home,away): return poisson_1x2(self.attack[home]*self.defence[away]*self.home_advantage/self.prior,self.attack[away]*self.defence[home]/self.prior)
 def update(self,home,away,home_goals,away_goals):
  for team,goals,opp in ((home,home_goals,away),(away,away_goals,home)):
   n=self.count[team];self.attack[team]=(self.attack[team]*n+goals)/(n+1);self.defence[opp]=(self.defence[opp]*self.count[opp]+goals)/(self.count[opp]+1);self.count[team]+=1

class EloThreeWay:
 def __init__(self,initial=1500.,k=20.,home_advantage=65.,draw_base=.25): self.initial=initial;self.k=k;self.home_advantage=home_advantage;self.draw_base=draw_base;self.ratings=defaultdict(lambda:initial)
 def predict(self,home,away):
  diff=(self.ratings[home]+self.home_advantage-self.ratings[away])/400; win=1/(1+10**(-diff)); draw=max(.05,self.draw_base*(1-abs(win-.5))); return np.array([draw,(1-draw)*win,(1-draw)*(1-win)])
 def update(self,home,away,result):
  p=self.predict(home,away);actual={'Local':1.,'Empate':.5,'Visita':0.}[result];expected=p[1]+.5*p[0];delta=self.k*(actual-expected);self.ratings[home]+=delta;self.ratings[away]-=delta
