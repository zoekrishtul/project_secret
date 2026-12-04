"""Data Divas: competitive, inventory-aware Part 2 pricing.

The agent uses only the supplied Part 1 model, Bellman table and permitted
current/past observations. It never reads simulator data, hidden valuations,
other agents' code, or future customers. One instance per matchup.
"""
from collections import deque
from pathlib import Path
import pickle
import numpy as np
import pandas as pd


class Agent:
    # Same submission interface and artifact names as the original agent.
    GRID = np.arange(0., 501., 1.)
    DP_GRID = np.r_[np.arange(0., 162., 2.), np.arange(165., 301., 5.),
                    np.arange(310., 501., 10.), 1000.]
    COLS = ['Covariate1', 'Covariate2', 'Covariate3', 'price_item']
    NAMES = ('recent', 'context', 'relative', 'ridge', 'follower', 'adaptive', 'phase', 'capacity_relative')
    ALPHAS = np.array([.35, .50, .65, .75, .85, .95, 1., 1.10, 1.25])
    RISKS = np.array([1., 1.55, .70, 2.25])

    def __init__(self, agent_number, params=None):
        params = {} if params is None else params
        self.this_agent_number = int(agent_number)
        self.opponent_number = 1 - self.this_agent_number
        self.project_part = params.get('project_part', 2)
        self.inventory_replenish = int(params.get('inventory_replenish', 20))
        base = Path(__file__).resolve().parent / 'helper_files_here'
        with (base / 'xgb_model.pkl').open('rb') as f:
            self.trained_model = pickle.load(f)
        self.booster = self.trained_model.get_booster()
        self.fast_predict = self.booster.feature_names in (None, self.COLS)
        self.V = np.load(base / 'bellman_values_xgb.npy')
        self._reset()

    def _reset(self):
        self.history = deque(maxlen=180)
        self.future = deque(maxlen=40)
        self.losses = np.full(len(self.NAMES), .35)
        self.model_updates = np.zeros(len(self.NAMES), dtype=int)
        self.policy_values = np.zeros((3, len(self.RISKS)))
        self.policy_counts = np.zeros(3)
        self.prev = None
        self.last_own = np.nan
        self.last_rival = np.nan
        self.last_winner = -1
        self.last_stocked = False
        self.step = 0
        self.dp = None
        self.rng = np.random.default_rng(1753 + self.this_agent_number)
        self.diagnostics = {'predictions': 0, 'abs_error_sum': 0.,
                            'log_crps_sum': 0., 'interval80_hits': 0,
                            'policy_counts': [0] * len(self.RISKS),
                            'alpha_sum': 0., 'competitive_decisions': 0,
                            'dp_rebuilds': 0, 'price_recovery_probes': 0}

    @staticmethod
    def _normalize(w):
        w = np.asarray(w, dtype=float)
        return w / max(w.sum(), 1e-15)

    @staticmethod
    def _quantile(x, w, levels):
        order = np.argsort(x)
        return np.asarray(x)[order][np.minimum(np.searchsorted(
            np.cumsum(np.asarray(w)[order]), levels, side='left'), len(x)-1)]

    def _demand(self, buyer):
        a = np.empty((len(self.GRID), 4), dtype=np.float32)
        a[:, :3] = buyer
        a[:, 3] = self.GRID
        if self.fast_predict:
            try:
                q = self.booster.inplace_predict(a, validate_features=False)
            except (TypeError, ValueError):
                self.fast_predict = False
                q = self.trained_model.predict_proba(pd.DataFrame(a, columns=self.COLS))[:, 1]
        else:
            q = self.trained_model.predict_proba(pd.DataFrame(a, columns=self.COLS))[:, 1]
        q = np.clip(np.nan_to_num(q, nan=0., posinf=1., neginf=0.), 0., 1.)
        # The original fitted XGB is not constrained to decrease in price.
        # Average the two monotone envelopes, preserving most of its signal.
        return .5 * (np.minimum.accumulate(q) + np.maximum.accumulate(q[::-1])[::-1]), q

    def _q_at(self, q, p):
        return np.interp(p, self.GRID, q, left=q[0], right=0.)

    def _features(self, buyer, m, t, s, o):
        return np.array([buyer[0], np.log1p(max(0., buyer[1])),
                         np.log1p(max(0., buyer[2])), np.log1p(m)/2,
                         min(o/t, 1.5), min(s/t, 1.5), t/20.])

    def _forecast(self, f, m, t, rival_base):
        """Multiple conditional price-distribution experts, fitted only to history."""
        prior = np.array([.55*m, .75*m, .9*m, m, 1.2*m, 1.6*m, 40.])
        prior = np.clip(prior, .01, 1000.)
        if not self.history:
            return [(prior, np.ones(len(prior))/len(prior))]*len(self.NAMES)
        h = list(self.history)
        p = np.array([r['price'] for r in h])
        F = np.array([r['f'] for r in h])
        base = np.array([r['m'] for r in h])
        ages = np.array([self.step-r['step'] for r in h])
        recent = self._normalize(.5**(ages/24.))
        scale = np.array([.75, .65, .75, .55, .8, .9, .8])
        dist = np.sum(((F-f)/scale)**2, axis=1)
        local = self._normalize(.5**(ages/65.) * (.04 + np.exp(-.5*dist)))
        ratio = np.clip(p / np.maximum(base, 5.), 0., 20.)
        relative = np.where(p >= 750., p, ratio * m)
        experts = [(p, recent), (p, local), (np.clip(relative,0.,1000.), local)]
        # Log-price regression with ridge shrinkage and empirical residuals.
        # Exclude explicit high/no-offer observations from the smooth fit.
        good = p < 750.
        if good.sum() >= 15:
            g = F[good]; target = np.log1p(p[good]); w = self._normalize(recent[good])
            mu = np.sum(w[:,None]*g, axis=0)
            X = (g-mu)/scale
            ym = np.dot(w, target)
            try:
                beta = np.linalg.solve(X.T@(w[:,None]*X)+.025*np.eye(X.shape[1]), X.T@(w*(target-ym)))
                pred = ym + ((f-mu)/scale)@beta
                err = target-ym-X@beta
                samples = np.clip(np.expm1(np.clip(pred+err, 0., np.log(1001.))),0.,1000.)
                # Preserve high-offer probability if it was observed.
                experts.append((np.r_[samples,p[~good]], self._normalize(np.r_[recent[good], recent[~good]])))
            except np.linalg.LinAlgError:
                experts.append(experts[1])
        else:
            experts.append(experts[1])
        # Reactive rivals: track their offsets from our PREVIOUS price.
        lag = np.array([r['lag_own'] for r in h]); valid = np.isfinite(lag) & (lag < 750.)
        if valid.sum() >= 5 and np.isfinite(self.last_own) and self.last_own < 750.:
            samples = np.clip(self.last_own+p[valid]-lag[valid],0.,1000.)
            experts.append((samples,self._normalize(recent[valid])))
        else:
            experts.append(experts[0])
        # Detect adaptive price adjustment following their own sale or no sale.
        old = np.array([r['lag_rival'] for r in h]); outcome = np.array([r['lag_win'] for r in h])
        valid = np.isfinite(old) & (old > .01) & (old < 750.) & (p < 750.)
        if valid.sum() >= 5 and self.last_stocked and np.isfinite(self.last_rival) and self.last_rival > .01:
            weights = recent[valid]*(.12+.88*(outcome[valid] == int(self.last_winner==self.opponent_number)))
            samples = np.clip(self.last_rival*p[valid]/old[valid],0.,1000.)
            experts.append((samples,self._normalize(weights)))
        else:
            experts.append(experts[0])
        # Periodic behavior (including high/low alternating offers), without
        # assuming agreement or communicating with the opponent.
        same = np.array([r['t']%2 == t%2 for r in h])
        experts.append((p,self._normalize(local*(.04+.96*same))))
        # A rival using a capacity-aware demand model may price differently
        # as its stock changes. Estimate its standalone Bellman benchmark
        # using OUR model, then learn a distribution of rival/benchmark ratios.
        cap_base = np.array([r['rival_base'] for r in h])
        cap_ratio = p / np.maximum(cap_base, 5.)
        cap_samples = np.where(p >= 750.,p,np.clip(cap_ratio*rival_base,0.,1000.))
        experts.append((cap_samples, local))
        return experts

    def _mixture(self, experts):
        # Prequential CRPS selects useful experts; keep a small hedge.
        scores = self.losses + .04/np.sqrt(1.+self.model_updates)
        w = np.exp(-np.clip((scores-scores.min())/.055,0,40))
        w = .96*self._normalize(w)+.04/len(w)
        x = np.concatenate([e[0] for e in experts]); weights = np.concatenate([a*e[1] for a,e in zip(w,experts)])
        # Very early prior, gone after a few valid observations.
        return x, self._normalize(weights), w

    def _record(self, last_sale):
        if self.prev is None or last_sale is None:
            return
        r = self.prev
        try:
            winner = int(last_sale[0]) if np.isfinite(last_sale[0]) else -1
            own = float(last_sale[1][self.this_agent_number]); rival = float(last_sale[1][self.opponent_number])
        except (TypeError, ValueError, IndexError):
            return
        if r['o'] > 0 and np.isfinite(rival) and rival >= 0.:
            actual = min(rival,1000.)
            if r['experts'] is not None:
                # Score predictions made BEFORE the observed rival offer. Use
                # quantile approximation of CRPS on log price, not training error.
                levels = np.arange(.05,1.,.1)
                for i,(x,w) in enumerate(r['experts']):
                    z = np.log1p(self._quantile(x,w,levels)); e = np.log1p(actual)-z
                    loss = float(2*np.mean(np.maximum(levels*e,(levels-1)*e)))
                    self.losses[i] = .93*self.losses[i]+.07*loss
                    self.model_updates[i] += 1
                x,w = r['mix']
                lo,med,hi = self._quantile(x,w,[.1,.5,.9])
                d = self.diagnostics; d['predictions'] += 1
                d['abs_error_sum'] += abs(med-actual)
                z = np.log1p(self._quantile(x,w,levels)); e = np.log1p(actual)-z
                d['log_crps_sum'] += float(2*np.mean(np.maximum(levels*e,(levels-1)*e)))
                d['interval80_hits'] += int(lo-1e-6 <= actual <= hi+1e-6)
            self.history.append(dict(f=r['f'],m=r['m'],price=actual,t=r['t'],step=r['step'],
                                     lag_own=r['lag_own'],lag_rival=r['lag_rival'],lag_win=r['lag_win'],rival_base=r['rival_base']))
            if r['options'] is not None and np.isfinite(own):
                self._learn_policy(r, own, rival, winner)
        self.last_own = own if r['s']>0 else np.nan
        self.last_rival = min(rival,1000.) if r['o']>0 and np.isfinite(rival) else np.nan
        self.last_stocked = r['o']>0
        self.last_winner = winner

    def _learn_policy(self, r, own, rival, winner):
        # The minimum stocked offer and observed purchase censor the unknown
        # valuation. For counterfactual offers use exact implications when
        # available, otherwise model-based conditional purchase probabilities.
        prices = r['options']; q = r['q']; threshold = min(own,rival)
        q0 = float(self._q_at(q,threshold))
        def cond(p):
            p = np.asarray(p); z = self._q_at(q,p)
            if winner >= 0:
                return np.where(p<=threshold,1.,np.clip(z/max(q0,1e-6),0.,1.))
            return np.where(p>=threshold,0.,np.clip((z-q0)/max(1.-q0,1e-6),0.,1.))
        win = (prices<rival).astype(float)+.5*(prices==rival)
        opp = (prices>rival).astype(float)+.5*(prices==rival)
        reward = (prices-r['c'])*cond(prices)*win + r['b']*float(cond(rival))*opp
        actual = (own-r['c']) if winner==self.this_agent_number else (r['b'] if winner==self.opponent_number else 0.)
        reward[r['arm']] = actual
        # Within-observation centering reduces variance. No long-run causal
        # claim is made for the counterfactual alternatives.
        bucket = r['bucket']; gain = np.clip(reward-reward.mean(),-120.,120.)
        self.policy_values[bucket] = .97*self.policy_values[bucket]+.03*gain
        self.policy_counts[bucket] += 1

    def _competition(self, q, prices, x, w):
        """Expected win and rival-sale probabilities, with exact tie handling."""
        order = np.argsort(x); x=x[order]; w=w[order]
        cum = np.r_[0.,np.cumsum(w)]
        rival_q = self._q_at(q,x)
        cumq = np.r_[0.,np.cumsum(w*rival_q)]
        left = np.searchsorted(x,prices,side='left'); right = np.searchsorted(x,prices,side='right')
        win = 1.-.5*(cum[left]+cum[right])
        opp = .5*(cumq[left]+cumq[right])
        return np.clip(win,0.,1.), np.clip(opp,0.,1.)

    def _rebuild_dp(self):
        """Finite-horizon two-inventory Bellman approximation (20 customers).

        Past ex-ante predicted demand/opponent distributions form a small
        empirical sample of future contexts. Opponent policy is held fixed
        conditional on these cases, except that a stocked-out rival cannot sell.
        Vectorize over own stock, rival stock, sampled contexts and prices.
        """
        if len(self.future)<10:
            return
        f=list(self.future); n=min(12,len(f))
        cases=[f[i] for i in np.linspace(0,len(f)-1,n,dtype=int)]
        qa=np.array([a[0] for a in cases],dtype=np.float32)
        own=np.array([a[1] for a in cases],dtype=np.float32)
        opp=np.array([a[2] for a in cases],dtype=np.float32)
        prices=self.DP_GRID.astype(np.float32)
        dp=np.zeros((21,21,21),dtype=np.float32)
        ownrev=own*prices; monrev=qa*prices
        for t in range(1,21):
            z=dp[t-1]; k=t
            si=np.minimum(np.arange(1,k+1),t-1); sm=np.minimum(np.arange(k),t-1)
            oi=np.minimum(np.arange(1,k+1),t-1); om=np.minimum(np.arange(k),t-1)
            base=z[si[:,None],oi[None,:]]
            c=base-z[sm[:,None],oi[None,:]]
            b=z[si[:,None],om[None,:]]-base
            score=ownrev[None,None,:,:]-c[:,:,None,None]*own[None,None,:,:]+b[:,:,None,None]*opp[None,None,:,:]
            dp[t,1:k+1,1:k+1]=base+score.max(axis=-1).mean(axis=-1)
            mc=z[si,0]-z[sm,0]
            dp[t,1:k+1,0]=z[si,0]+(monrev[None,:,:]-mc[:,None,None]*qa[None,:,:]).max(axis=-1).mean(axis=-1)
            if k<20:
                dp[t,k+1:,:k+1]=dp[t,k:k+1,:k+1]
                dp[t,:,k+1:]=dp[t,:,k:k+1]
        self.dp=dp
        self.diagnostics['dp_rebuilds']+=1

    def _costs(self,t,s,o):
        if t<=1: return 0.,0.
        if o<=0 or self.dp is None:
            c=max(0.,float(self.V[t-1,s]-self.V[t-1,s-1]))
            if o>0: c*=.35+.65*max(0.,1.-o/t)
            return (0. if s>=t else c),0.
        v=self.dp[t-1]; base=float(v[s,o]); c=max(0.,base-float(v[s-1,o])); b=max(0.,float(v[s,o-1])-base)
        # Shrink sampled DP toward a stable conservative inventory value.
        return .85*c,.85*b

    def action(self, obs):
        buyer,last_sale,_,inventories,time_until_replenish=obs
        if self.step and last_sale is not None:
            try:
                if not np.isfinite(np.asarray(last_sale[1],float)).any(): self._reset()
            except (ValueError,TypeError): pass
        self._record(last_sale)
        self.step+=1
        buyer=np.asarray(buyer,dtype=float).reshape(3)
        s=max(0,min(20,int(inventories[self.this_agent_number])))
        o=max(0,min(20,int(inventories[self.opponent_number])))
        t=max(1,min(20,int(time_until_replenish)))
        if s<=0 and o<=0:
            self.prev=None; self.last_own=np.nan; self.last_stocked=False
            return 500.
        q,raw_q=self._demand(buyer); m=float(self.GRID[np.argmax(self.GRID*q)])
        rc=max(0.,float(self.V[t-1,o]-self.V[t-1,o-1])) if o>0 and t>1 else 0.
        rival_base=float(self.GRID[::5][np.argmax((self.GRID[::5]-rc)*raw_q[::5])])
        f=self._features(buyer,m,t,s,o)
        if t==20 and self.step>1: self._rebuild_dp()
        c,b=self._costs(t,s,o) if s>0 else (0.,0.)
        r=dict(f=f,m=m,t=t,s=s,o=o,step=self.step,q=q,rival_base=rival_base,lag_own=self.last_own,
               lag_rival=self.last_rival if self.last_stocked else np.nan,
               lag_win=int(self.last_winner==self.opponent_number),experts=None,options=None)
        self.prev=r
        if o<=0:
            return 500. if s<=0 else float(self.GRID[np.argmax((self.GRID-c)*q)])
        experts=self._forecast(f,m,t,rival_base); x,w,weights=self._mixture(experts)
        r['experts']=experts; r['mix']=(x,w)
        # Sample future contexts using predictions made before the outcome.
        coarse=self.DP_GRID; cq=self._q_at(q,coarse); cw,co=self._competition(q,coarse,x,w)
        if s>0: self.future.append((cq,cq*cw,co))
        if s<=0: return 500.
        # Include integer prices, adaptive alpha candidates, and exact rival
        # quotes/one-cent undercuts. The latter avoid coarse-grid tie losses.
        qs=self._quantile(x,w,np.linspace(.02,.98,33))
        latest=np.array([h['price'] for h in list(self.history)[-24:]])
        special=np.r_[qs,latest,m*self.ALPHAS]
        special=special[(special>=0.)&(special<=500.)]
        prices=np.unique(np.r_[self.GRID,special,np.maximum(0.,special-.01),1000.])
        demand=self._q_at(q,prices); win,op=self._competition(q,prices,x,w)
        # No hard 85% discount floor. Inventory scarcity itself determines the
        # opportunity cost; a deliberately uncompetitive offer is always allowed.
        core=(prices-c)*demand
        objectives=core[None,:]*win[None,:]**self.RISKS[:,None]+b*op[None,:]
        options=prices[np.argmax(objectives,axis=1)]
        bucket=0 if s/t<.40 else (1 if s/t<.85 else 2)
        values=self.policy_values[bucket]
        # Use a balanced policy until feedback is sufficient, then select the
        # adaptive aggressiveness via discounted paired reward + small exploration.
        arm=0
        if self.policy_counts[bucket]>=12:
            arm=int(np.argmax(values+np.array([.35,0.,0.,-.25])))
            if self.rng.random()<.035: arm=int(self.rng.integers(len(options)))
        price=float(options[arm]);
        # Independent recovery probe for a clearly reactive rival: avoid being
        # trapped indefinitely by a downward-price feedback loop. No coordination.
        if (self.step%37==0 and len(self.history)>=20 and weights[4]+weights[5]>.60
                and price<.20*max(m,1.) and m>15. and s>0):
            price=m; options=options.copy(); options[arm]=price
            self.diagnostics['price_recovery_probes']+=1
        r.update(options=options,arm=arm,bucket=bucket,c=c,b=b)
        d=self.diagnostics; d['policy_counts'][arm]+=1; d['alpha_sum']+=price/max(m,1.)
        d['competitive_decisions']+=1
        return float(price) if np.isfinite(price) and price>=0. else float(m)
