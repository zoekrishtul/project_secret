import random
import pickle
import os
import numpy as np
import pandas as pd


'''
This template serves as a starting point for your Part 2 agent .
'''


class Agent(object):
    # Optional ablation switches for local experiments. The leaderboard uses
    # these defaults; no extra runtime configuration or helper files required.
    ENABLE_COMPETITIVE_DP = True
    ENABLE_CALIBRATION = True
    ENABLE_POLICY_LEARNING = True

    # Strategic additions. Disable these five switches to compare against
    # the previous Ultimate agent; its three original switches are above.
    ENABLE_STRUCTURAL_MODELS = True
    ENABLE_INVERSE_BELLMAN = True
    ENABLE_CHANGE_DETECTION = True
    ENABLE_STRATEGIC_LOOKAHEAD = True
    ENABLE_EXPANDED_POLICIES = True
    INVERSE_ALPHAS = np.array([0., .35, .65, 1., 1.35, 1.75, 2.25])
    EMA_SPECS = ((4,2.), (10,4.), (20,8.), (30,15.))

    def __init__(self, agent_number, params={}):
        self.this_agent_number = agent_number  # index for this agent
        
        self.project_part = params['project_part'] 

        ### starting remaining inventory and inventory replenish rate are provided
        ## every time the inventory is replenished, it is set to the inventory limit
        ## the inventory_replenish rate is how often the inventory is replenished
        ## inventory is reset to a uniformly random integer from 7 to 20 every 20 customers.
        self.remaining_inventory = params['inventory_limit']
        self.inventory_replenish = params['inventory_replenish']

        ### useful if you want to use a more complex price prediction model
        ### do not rename agent_part2.py or the helper_files_here folder
        ### complications: pickle works with any machine learning models defined in sklearn, xgboost, etc.
        ### custom classes must also be importable when the saved model is loaded
        ### refer to 'model_training/purchase_model_baseline.ipynb' for a quick tutorial on how to use pickle
        self.filename = os.path.join(os.path.dirname(__file__), 'helper_files_here', 'xgb_model.pkl')
        with open(self.filename, 'rb') as file:
            self.trained_model = pickle.load(file)
        self.price_grid = np.linspace(0, 500, 501)  # Baseline grid, not a pricing restriction.
        self.V = np.load(os.path.join(os.path.dirname(__file__), "helper_files_here", "bellman_values_xgb.npy"))

        ### potentially useful for Part 2 -- When competition is between two agents
        ### and you want to keep track of the opponent's status
        self.opponent_number = 1 - agent_number  # index for opponent

        # Online opponent observations, stored only when the opponent had stock.
        self.opponent_history = []
        self.own_price_history = []
        self.last_buyer = None
        self.last_opponent_stocked = False
        self.prev = None
        self.last_own_price = np.nan
        self.last_rival_price = np.nan
        self.last_winner = -1
        self.step = 0

        self.cols = ["Covariate1", "Covariate2", "Covariate3", "price_item"]
        self.names = ("slow", "fast", "context", "relative", "bellman_ratio",
                      "bellman_affine", "ridge", "follower", "reactive", "last")
        if self.ENABLE_STRUCTURAL_MODELS:
            self.names += ("struct_follower", "struct_adaptive", "struct_ema")
        if self.ENABLE_INVERSE_BELLMAN:
            self.names += ("inverse_bellman",)
        self.losses = np.full(len(self.names), 0.25)
        self.model_updates = np.zeros(len(self.names), dtype=int)
        self.expert_weights = np.ones(len(self.names)) / len(self.names)
        self.future = []
        self.competitive_V = None
        self.dp_last_step = -100
        self.structure = {}
        self.strategy_weights = {}
        self.error_level = None
        self.change_cusum = 0.
        self.last_change_step = -100

        # A light calibration of the pretrained demand model, learned from
        # the purchase/no-purchase outcome at the cheapest stocked offer.
        self.cal_bias = 0.0
        self.cal_count = 0

        # Pricing policies use different levels of caution about predicted wins.
        # 1.0 is the actual expected-value objective; other powers are heuristics.
        self.risks = np.array([1.0, 0.8, 1.3])
        self.n_policies = len(self.risks) + (2 if self.ENABLE_EXPANDED_POLICIES else 0)
        self.policy_values = np.zeros((3, self.n_policies))
        self.policy_counts = np.zeros(3)
        self.diagnostics = {"dp_rebuilds": 0, "forecast_updates": 0,
                            "calibration_updates": 0, "policy_counts": [0] * self.n_policies,
                            "zero_score_fallbacks": 0, "change_points": 0,
                            "lookahead_calls": 0, "lookahead_changes": 0,
                            "inverse_alpha": None, "structural_forecasts": 0}

        # Use a single-threaded XGBoost model, as required by the project.
        # The saved training model was fit with n_jobs=1. Fall back to its
        # standard DataFrame interface if the fast prediction path is unavailable.
        self.booster = None
        try:
            booster = self.trained_model.get_booster()
            if booster.feature_names is None or list(booster.feature_names) == self.cols:
                booster.set_param({"nthread": 1})
                self.booster = booster
        except (AttributeError, TypeError, ValueError):
            pass

    @staticmethod
    def _normalize(weights):
        w = np.asarray(weights, dtype=float)
        total = w.sum()
        if not np.isfinite(total) or total <= 0:
            return np.full(len(w), 1.0 / len(w))
        return w / total

    @staticmethod
    def _quantile(values, weights, levels):
        order = np.argsort(values)
        x = np.asarray(values)[order]
        w = np.asarray(weights)[order]
        ix = np.searchsorted(np.cumsum(w), levels, side="left")
        return x[np.minimum(ix, len(x) - 1)]

    @staticmethod
    def _crps(values, weights, actual):
        # Exact weighted empirical CRPS on log price; smaller is better.
        # Sorting avoids the quadratic pairwise-distance calculation.
        x = np.log1p(np.maximum(0.0, np.asarray(values)))
        order = np.argsort(x)
        x, w = x[order], np.asarray(weights)[order]
        before = np.cumsum(w) - w
        spread = np.sum(w * x * (2 * before + w - 1))
        return max(0.0, float(np.dot(w, np.abs(x - np.log1p(actual))) - spread))

    def _demand(self, buyer):
        # Prepare customer features for every possible price. Same customer,
        # 501 different prices, four features in the original training order.
        a = np.empty((len(self.price_grid), 4), dtype=np.float32)
        a[:, :3] = buyer
        a[:, 3] = self.price_grid
        if self.booster is not None:
            try:
                raw = self.booster.inplace_predict(a, validate_features=False)
            except (TypeError, ValueError, AttributeError):
                self.booster = None
                raw = self.trained_model.predict_proba(pd.DataFrame(a, columns=self.cols))[:, 1]
        else:
            raw = self.trained_model.predict_proba(pd.DataFrame(a, columns=self.cols))[:, 1]
        raw = np.clip(np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=0.0), 0, 1)
        # Demand must be nonincreasing in price in the willingness-to-pay model.
        # Average two monotone envelopes to repair small XGB violations.
        q0 = 0.5 * (np.minimum.accumulate(raw) + np.maximum.accumulate(raw[::-1])[::-1])
        # Keep online calibration conservative: at most +/- 0.25 log-odds.
        if self.ENABLE_CALIBRATION and self.cal_count >= 40:
            e = np.exp(self.cal_bias)
            q = q0 * e / (1.0 - q0 + q0 * e)
        else:
            q = q0.copy()
        return q, raw, q0

    def _q_at(self, q, prices):
        return np.interp(prices, self.price_grid, q, left=q[0], right=0.0)

    def _reference(self, raw, t, stock):
        # Use our original $5-grid monopoly Bellman model as a proxy for a
        # capacity-aware opponent; never inspect an opponent's actual model.
        if stock <= 0:
            return 0.0
        c = float(self.V[t-1, stock] - self.V[t-1, stock-1])
        return float(self.price_grid[::5][np.argmax(raw[::5] * (self.price_grid[::5] - c))])

    @staticmethod
    def _context(buyer, static_price, reference, t, s, o):
        return np.r_[buyer, np.log1p(static_price), np.log1p(reference),
                     min(s / t, 1.5), min(o / t, 1.5), t / 20.0]

    def _affine(self, ref, p, w):
        # Recency-weighted ridge regression of actual rival prices on the
        # rival's estimated standalone Bellman prices (Mike's approach).
        w = self._normalize(w)
        dr = ref - np.dot(w, ref)
        dp = p - np.dot(w, p)
        beta = np.dot(w, dr * dp) / (np.dot(w, dr * dr) + 25.0)
        return float(np.clip(beta, 0.0, 1.5))

    def _rule_features(self, raw, t, o):
        """Candidate rival Bellman policies and historical averages, known ex ante."""
        grid = self.price_grid[::5]
        cost = max(0., float(self.V[t-1,o]-self.V[t-1,o-1])) if o>0 else 0.
        refs = grid[np.argmax(raw[None,::5]*(grid[None,:]-self.INVERSE_ALPHAS[:,None]*cost),axis=1)]
        # A historical undercutter usually averages OUR quotes, not its own.
        # Fit both possibilities; own quotes with no stock are excluded.
        ema=[]
        for p in (np.asarray(self.own_price_history), np.array([r['price'] for r in self.opponent_history])):
            for window, hl in self.EMA_SPECS:
                x=p[-window:]
                ema.append(float(self._normalize(.5**(np.arange(len(x))[::-1]/hl))@x) if len(x) else np.nan)
        return refs,np.asarray(ema),cost

    def _structural_forecasts(self, experts, refs_now, ema_now, opp_cost):
        """Learn explicit rival pricing rules; compare ex-ante forecasts online.

        Fitted parameters describe observable behavior, not the opponent's
        private source code. Preserve uncertainty with empirical residuals.
        """
        self.structure={}
        h=self.opponent_history
        if len(h)<8:
            if self.ENABLE_STRUCTURAL_MODELS: experts.extend([experts[7],experts[8],experts[1]])
            if self.ENABLE_INVERSE_BELLMAN: experts.append(experts[4])
            return experts
        p=np.array([r['price'] for r in h]); age=np.array([self.step-r['step'] for r in h]); rec=.5**(age/18.)
        lag=np.array([r['lag_own'] for r in h]); old=np.array([r['lag_rival'] for r in h]); won=np.array([r['lag_win'] for r in h],bool)
        if self.ENABLE_STRUCTURAL_MODELS:
            # Follower: estimate intercept and sensitivity to our last offer.
            good=np.isfinite(lag)&(lag<500)&(p<=500)
            if good.sum()>=8 and np.isfinite(self.last_own_price):
                a,b,w=lag[good],p[good],self._normalize(rec[good]); am,bm=w@a,w@b
                slope=float(np.clip(np.dot(w,(a-am)*(b-bm))/(np.dot(w,(a-am)**2)+4.),0,1.6))
                intercept=float(bm-slope*am); err=b-intercept-slope*a
                self.structure['follower']=(intercept,slope,err,w)
                experts.append((np.clip(intercept+slope*self.last_own_price+err,0,1000),w))
            else: experts.append(experts[7])
            # Adaptive: separate multiplicative reactions after sale and miss.
            good=np.isfinite(old)&(old>.01)&(old<=500)&(p>.01)&(p<=500)
            outcomes=[]
            for outcome in (False,True):
                use=good&(won==outcome)
                if use.sum()<4: outcomes.append(None); continue
                w=self._normalize(rec[use]); ratio=np.clip(np.log(p[use]/old[use]),-2,2)
                center=float(self._quantile(ratio,w,[.5])[0]); outcomes.append((center,ratio-center,w))
            if all(v is not None for v in outcomes):
                self.structure['adaptive']=outcomes
                if np.isfinite(self.last_rival_price) and self.last_rival_price>.01:
                    center,err,w=outcomes[int(self.last_winner==self.opponent_number)]
                    experts.append((np.clip(self.last_rival_price*np.exp(center+err),0,1000),w))
                else: experts.append(experts[8])
            else: experts.append(experts[8])
            # Moving-average undercutter: infer window, discount and whether
            # a monopoly Bellman reference caps the resulting quote.
            em=np.array([r['ema'] for r in h]); ref=np.array([r['ref'] for r in h]); costs=np.array([r['opp_cost'] for r in h]); best=None
            for j in range(2*len(self.EMA_SPECS)):
                good=np.isfinite(em[:,j])&(p<=500)
                if good.sum()<8 or not np.isfinite(ema_now[j]): continue
                a,b,c,r=em[good,j],p[good],costs[good],ref[good]; w=self._normalize(rec[good])
                offsets=np.unique(np.clip(np.r_[0.,1.,2.,5.,self._quantile(a-b,w,[.5])[0]],-10,30))
                for offset in offsets:
                    under=np.maximum(0,a-offset)
                    for cap in (False,True):
                        pred=np.where(under>c,np.minimum(r,under),r) if cap else under
                        err=b-pred; loss=float(w@np.abs(err))
                        if best is None or loss<best[0]: best=(loss,j,float(offset),cap,err,w)
            if best is not None:
                _,j,offset,cap,err,w=best; z=max(0,ema_now[j]-offset)
                if cap: z=min(refs_now[3],z) if z>opp_cost else refs_now[3]
                self.structure['ema']=(j,offset,cap,err,w)
                experts.append((np.clip(z+err,0,1000),w))
            else: experts.append(experts[1])
        if self.ENABLE_INVERSE_BELLMAN:
            # Inverse optimization: estimate alpha in max q(p)*(p-alpha*C).
            # Regularization favors alpha=1 when inventory effects are weak.
            candidates=np.array([r['inverse_refs'] for r in h]); good=p<=500; best=None
            if good.sum()>=12:
                w=self._normalize(rec[good]); y=p[good]; z=candidates[good]
                for i,alpha in enumerate(self.INVERSE_ALPHAS):
                    offset=float(self._quantile(y-z[:,i],w,[.5])[0]); err=y-z[:,i]-offset
                    loss=float(w@np.abs(err))+.15*abs(alpha-1.)
                    if best is None or loss<best[0]: best=(loss,i,offset,err,w)
            if best is not None:
                _,i,offset,err,w=best; alpha=float(self.INVERSE_ALPHAS[i]); self.structure['inverse']=(alpha,offset)
                self.diagnostics['inverse_alpha']=alpha
                experts.append((np.clip(refs_now[i]+offset+err,0,1000),w))
            else: experts.append(experts[4])
        self.diagnostics['structural_forecasts']+=1
        return experts

    def _detect_change(self, loss):
        """Cumulative surprise detector: shorten memory after sustained errors."""
        if not self.ENABLE_CHANGE_DETECTION: return
        if self.error_level is None: self.error_level=float(loss); return
        baseline=self.error_level; self.error_level=.98*baseline+.02*loss
        self.change_cusum=max(0.,.94*self.change_cusum+min(loss,2.)-baseline-.10)
        if self.step>=35 and self.step-self.last_change_step>=40 and self.change_cusum>2.2:
            self._reset_regime(24)

    def _reset_regime(self, keep):
        self.opponent_history=self.opponent_history[-keep:]
        self.losses=.45*self.losses+.55*np.mean(self.losses)
        self.model_updates=np.minimum(self.model_updates,12)
        self.policy_values*=.35; self.policy_counts=np.minimum(self.policy_counts,10)
        self.change_cusum=0.; self.last_change_step=self.step; self.competitive_V=None
        self.diagnostics['change_points']+=1

    def _check_stable_shift(self):
        # Detect a persistent level change after a nearly constant regime.
        # Compare recent quotes with an earlier robust median and dispersion.
        h=self.opponent_history
        if not self.ENABLE_CHANGE_DETECTION or len(h)<20 or self.step-self.last_change_step<40: return
        p=np.log1p([r['price'] for r in h[-20:]])
        base=np.median(p[:-4]); spread=np.median(np.abs(p[:-4]-base))
        delta=p[-4:]-base
        if spread<.05 and (np.all(delta>.25) or np.all(delta<-.25)) and np.ptp(p[-4:])<.10:
            self._reset_regime(4)


    def _strategic_price(self, prices, exact, chosen, options, q, x, w, t, s, o):
        """Two-customer receding-horizon best response, with Bellman terminal value.

        Simulate the three possible current sale outcomes and the rival's
        next reaction. Choose the next quote against a distribution, never
        with advance knowledge of the rival's actual next quote or buyer.
        """
        if (not self.ENABLE_STRATEGIC_LOOKAHEAD or self.competitive_V is None or t<2
                or s<=0 or o<=0 or len(self.future)<12 or len(self.opponent_history)<16): return chosen
        mf=self.strategy_weights.get('struct_follower',0.)+self.strategy_weights.get('follower',0.)
        ma=self.strategy_weights.get('struct_adaptive',0.)+self.strategy_weights.get('reactive',0.)
        if 'follower' not in self.structure or self.structure['follower'][1]<.25: mf=0.
        if 'adaptive' not in self.structure or abs(self.structure['adaptive'][0][0]-self.structure['adaptive'][1][0])<.025: ma=0.
        em=self.structure.get('ema')
        mm=self.strategy_weights.get('struct_ema',0.) if em is not None and em[0]<len(self.EMA_SPECS) else 0.
        mass=mf+ma+mm
        if mass<.40 or np.ptp([r['price'] for r in self.opponent_history[-12:]])<1e-8: return chosen
        shortlist=list(np.unique(np.r_[chosen,options]))
        for i in np.argsort(exact)[-25:][::-1]:
            if all(abs(prices[i]-v)>=1. for v in shortlist): shortlist.append(prices[i])
            if len(shortlist)>=10: break
        cand=np.asarray(shortlist,float)
        if o<=2: cand=np.unique(np.r_[cand,prices[-1]])
        z=self._quantile(x,w,(np.arange(6)+.5)/6)
        cp=cand[:,None]; rz=z[None,:]; tie=cp==rz
        own=self._q_at(q,cand)[:,None]*((cp<rz)+.5*tie)
        opp=self._q_at(q,z)[None,:]*((cp>rz)+.5*tie)
        none=np.maximum(0,1-own-opp)
        P0=np.broadcast_to(cp,own.shape).ravel(); R0=np.broadcast_to(rz,own.shape).ravel(); K=len(P0)
        terminal=self.competitive_V[t-2]; old=self.competitive_V[t-1]
        contexts=[self.future[i] for i in np.linspace(0,len(self.future)-2,3,dtype=int)]
        correction=np.zeros_like(own); levels=np.array([.17,.5,.83])
        for ss,oo,outcome,prob in ((s-1,o,False,own),(s,o-1,True,opp),(s,o,False,none)):
            if ss<=0 or oo<=0 or not np.any(prob>1e-9): continue
            support=[]; weights=[]
            if mf>0:
                a,b,err,ew=self.structure['follower']; res=self._quantile(err,ew,levels)
                support.append(np.clip(a+b*P0[:,None]+res,0,1000)); weights.extend([mf/3]*3)
            if ma>0:
                center,err,ew=self.structure['adaptive'][int(outcome)]; res=self._quantile(err,ew,levels)
                support.append(np.clip(R0[:,None]*np.exp(center+res),0,1000)); weights.extend([ma/3]*3)
            # If the learned rival averages OUR prices, the hypothetical
            # current quote is the newest observation in its next average.
            if mm>0:
                j,offset,cap,err,ew=em; window,hl=self.EMA_SPECS[j]
                prior=np.asarray(self.own_price_history[-(window-1):]); n=len(prior)
                ewavg=self._normalize(.5**(np.arange(n+1)[::-1]/hl))
                ema_next=np.maximum(0.,float(ewavg[:-1]@prior)+ewavg[-1]*P0-offset)
                res=self._quantile(err,ew,levels)
                weights.extend([mm/3]*3)
            W=self._normalize(weights)
            grid=np.broadcast_to(self.price_grid[::5],(K,len(self.price_grid[::5])))
            cost=max(0.,float(terminal[ss,oo]-terminal[ss-1,oo])); benefit=max(0.,float(terminal[ss,oo-1]-terminal[ss,oo])); future=np.zeros(K)
            for demand,raw,_ in contexts:
                local=list(support)
                if mm>0:
                    center=ema_next
                    if cap:
                        rc=max(0.,float(self.V[t-2,oo]-self.V[t-2,oo-1])); ref=self._reference(raw,t-1,oo)
                        center=np.where(center>rc,np.minimum(ref,center),ref)
                    local.append(np.clip(center[:,None]+res,0,1000))
                Z=np.concatenate(local,axis=1)
                nxt=np.clip(np.concatenate([grid,Z,Z-.01],axis=1),0,500)
                gt=Z[:,None,:]>nxt[:,:,None]; eq=Z[:,None,:]==nxt[:,:,None]
                A=(gt+.5*eq)@W; lt=(~gt&~eq)+.5*eq
                qn=self._q_at(demand,nxt); qz=self._q_at(demand,Z)
                B=np.sum(lt*(qz*W)[:,None,:],axis=-1)
                future+=(qn*A*(nxt-cost)+benefit*B).max(axis=1)/len(contexts)
            # Subtract stationary continuation to avoid counting it twice.
            delta=(terminal[ss,oo]+future-old[ss,oo]).reshape(prob.shape)
            correction+=prob*np.clip(delta,-30.,30.)
        adjusted=np.interp(cand,prices,exact)+.60*mass*correction.mean(axis=1)
        best=int(np.argmax(adjusted)); base=int(np.argmin(abs(cand-chosen)))
        self.diagnostics['lookahead_calls']+=1
        if adjusted[best]>adjusted[base]+.35:
            result=float(cand[best]); self.diagnostics['lookahead_changes']+=int(abs(result-chosen)>1e-9); return result
        return chosen

    def _forecast(self, f, static_price, reference, inverse_refs, ema, opp_cost):
        # Each expert predicts a distribution, not just a mean price.
        if not self.opponent_history:
            x = np.clip(np.array([40., .55*reference, .8*reference, reference,
                                 1.15*reference, static_price]), 0, 500)
            w = np.ones(len(x)) / len(x)
            self.structure = {}
            return [(x, w)] * len(self.names)

        h = self.opponent_history
        p = np.array([r["price"] for r in h])
        age = np.array([self.step-r["step"] for r in h])
        F = np.array([r["f"] for r in h])
        m = np.array([r["m"] for r in h])
        refs = np.array([r["ref"] for r in h])
        slow = self._normalize(.5**(age/35.0))
        fast = self._normalize(.5**(age/5.0))
        scale = np.maximum(F.std(axis=0), [.25,.25,.25,.30,.30,.30,.30,.20])
        d = np.sum(((F-f)/scale)**2, axis=1)
        local = self._normalize(slow * (.02 + np.exp(-.5*d)))
        experts = [(p, slow), (p, fast), (p, local)]

        # Customer-relative and capacity-relative forecasts.
        rel = np.where(p>500, p, p*static_price/np.maximum(m, 5.0))
        rat = np.where(p>500, p, p*reference/np.maximum(refs, 5.0))
        experts += [(np.clip(rel,0,1000), local), (np.clip(rat,0,1000), local)]
        good = (p<=500) & (refs>0)
        if good.sum() >= 10:
            beta = self._affine(refs[good], p[good], slow[good])
            z = np.where(good, p+beta*(reference-refs), p)
            experts.append((np.clip(z,0,1000), local))
        else:
            experts.append(experts[4])

        # Regularized log-price regression on customer and inventory context.
        good = p <= 500
        if good.sum() >= 16:
            w = self._normalize(slow[good])
            g = F[good]
            mu = w @ g
            X = (g-mu)/scale
            y = np.log1p(p[good]); ym = w @ y
            try:
                b = np.linalg.solve(X.T @ (w[:,None]*X) + .06*np.eye(X.shape[1]),
                                    X.T @ (w*(y-ym)))
                center = ym + ((f-mu)/scale) @ b
                errors = y-ym-X@b
                samples = np.expm1(np.clip(center+errors, 0, np.log1p(1000)))
                experts.append((np.r_[samples,p[~good]], self._normalize(np.r_[slow[good],slow[~good]])))
            except np.linalg.LinAlgError:
                experts.append(experts[2])
        else:
            experts.append(experts[2])

        # Reactive opponent: follows our previous posted price.
        lag = np.array([r["lag_own"] for r in h])
        good = np.isfinite(lag) & (lag<500) & (p<=500)
        if good.sum()>=5 and np.isfinite(self.last_own_price) and self.last_own_price<500:
            z = self.last_own_price + p[good] - lag[good]
            experts.append((np.clip(z,0,1000),self._normalize(fast[good])))
        else:
            experts.append(experts[1])

        # Reactive opponent: raises or lowers its last quote after a sale/miss.
        old = np.array([r["lag_rival"] for r in h])
        won = np.array([r["lag_win"] for r in h])
        good = np.isfinite(old)&(old>.01)&(old<=500)&(p<=500)
        if good.sum()>=5 and np.isfinite(self.last_rival_price) and self.last_rival_price>.01:
            match = won[good] == (self.last_winner==self.opponent_number)
            w = fast[good]*(.05+.95*match)
            z = self.last_rival_price * p[good]/old[good]
            experts.append((np.clip(z,0,1000),self._normalize(w)))
        else:
            experts.append(experts[1])

        # Persistence is useful for constant and slowly changing competitors.
        if np.isfinite(self.last_rival_price):
            experts.append((np.array([self.last_rival_price]),np.ones(1)))
        else:
            experts.append(experts[1])
        if self.ENABLE_STRUCTURAL_MODELS or self.ENABLE_INVERSE_BELLMAN:
            experts=self._structural_forecasts(experts,inverse_refs,ema,opp_cost)
        return experts

    def _mixture(self, experts):
        # Prequential forecast scoring: models predict before the quote is seen.
        # Exponential weighting with a small hedge against changing strategies.
        scores = self.losses + .035/np.sqrt(1+self.model_updates)
        a = np.exp(-np.clip((scores-scores.min())/.065,0,40))
        a = .96*self._normalize(a)+.04/len(a)
        self.expert_weights = a
        self.strategy_weights = dict(zip(self.names,map(float,a)))
        x = np.concatenate([e[0] for e in experts])
        w = self._normalize(np.concatenate([a[i]*e[1] for i,e in enumerate(experts)]))
        # If the rival posted exactly the same stocked quote five consecutive
        # rounds, retain a strong atom at that quote (not a Gaussian blur).
        h = self.opponent_history[-5:]
        if len(h)==5 and self.step-h[-1]["step"]==1 and h[-1]["step"]-h[0]["step"]==4:
            p = np.array([r["price"] for r in h])
            if np.ptp(p)<=1e-8:
                x = np.r_[x,p[-1]]; w = np.r_[.03*w,.97]
        return x, self._normalize(w)

    def _competition(self, q, prices, x, w):
        # Probability of strictly beating the rival + half of exact ties.
        # Rival sale probability also requires the customer to accept its price.
        order = np.argsort(x); x=x[order]; w=w[order]
        c = np.r_[0.,np.cumsum(w)]
        cq = np.r_[0.,np.cumsum(w*self._q_at(q,x))]
        l = np.searchsorted(x,prices,side="left")
        r = np.searchsorted(x,prices,side="right")
        win = 1.-.5*(c[l]+c[r])
        rival_sale = .5*(cq[l]+cq[r])
        return np.clip(win,0,1), np.clip(rival_sale,0,1)

    def _learn_policy(self, r, own, rival, winner):
        # Estimate one-step value of each pricing policy using only permitted
        # observations. Customer valuation is censored, never accessed.
        # Counterfactual estimates hold the rival's simultaneous offer fixed;
        # they do NOT establish long-run causal effects on reactive rivals.
        prices = r["options"]
        q = r["q"]
        threshold = min(own,rival)
        q0 = float(self._q_at(q,threshold))
        def cond(p):
            p=np.asarray(p); z=self._q_at(q,p)
            if winner>=0:
                return np.where(p<=threshold,1.,np.clip(z/max(q0,1e-6),0.,1.))
            return np.where(p>=threshold,0.,np.clip((z-q0)/max(1-q0,1e-6),0.,1.))
        win=(prices<rival).astype(float)+.5*(prices==rival)
        op=(prices>rival).astype(float)+.5*(prices==rival)
        reward=(prices-r["cost"])*cond(prices)*win+r["benefit"]*float(cond(rival))*op
        bucket=r["bucket"]
        gain=np.clip(reward-reward.mean(),-100,100)
        self.policy_values[bucket]=.96*self.policy_values[bucket]+.04*gain
        self.policy_counts[bucket]+=1

    def _process_last_sale(self, last_sale, state, inventories, time_until_replenish):
        '''This function updates your internal state based on the last sale that occurred.'''
        if self.prev is None or last_sale is None:
            return
        r = self.prev
        try:
            # Keep track of who, if anyone, the customer bought from.
            winner = int(last_sale[0]) if np.isfinite(last_sale[0]) else -1
            # Keep track of the prices that were offered in the last sale.
            own = float(last_sale[1][self.this_agent_number])
            rival = float(last_sale[1][self.opponent_number])
        except (TypeError,ValueError,IndexError):
            return
        # Keep track of the inventory levels after the last sale.
        self.remaining_inventory = inventories[self.this_agent_number]
        # A price from an out-of-stock opponent is not a competitive observation.
        if r["o"]>0 and np.isfinite(rival) and rival>=0:
            actual = min(rival,1000.)
            if r["experts"] is not None:
                for i,(x,w) in enumerate(r["experts"]):
                    loss=self._crps(x,w,actual)
                    self.losses[i]=.90*self.losses[i]+.10*loss
                    self.model_updates[i]+=1
                self.diagnostics["forecast_updates"]+=1
                if r.get("mix") is not None:
                    self._detect_change(self._crps(*r["mix"],actual))
            self.opponent_history.append(dict(f=r["f"],m=r["m"],ref=r["ref"],
                price=actual,step=r["step"],lag_own=r["lag_own"],
                lag_rival=r["lag_rival"],lag_win=r["lag_win"],
                inverse_refs=r["inverse_refs"],ema=r["ema"],opp_cost=r["opp_cost"]))
            self.opponent_history=self.opponent_history[-200:]
            self._check_stable_shift()
            if self.ENABLE_POLICY_LEARNING and r["options"] is not None and np.isfinite(own) and own>=0:
                self._learn_policy(r,own,rival,winner)

        # Demand calibration uses the minimum AVAILABLE offer, even if the
        # competitor made the sale. No hidden willingness-to-pay is needed.
        available=[]
        if r["s"]>0 and np.isfinite(own) and own>=0: available.append(own)
        if r["o"]>0 and np.isfinite(rival) and rival>=0: available.append(rival)
        if self.ENABLE_CALIBRATION and available and min(available)<=500:
            z=float(self._q_at(r["q0"],min(available)))
            e=np.exp(self.cal_bias); pred=z*e/(1-z+z*e)
            self.cal_bias=float(np.clip(.997*self.cal_bias+.015*((winner>=0)-pred),-.25,.25))
            self.cal_count+=1
            self.diagnostics["calibration_updates"]+=1
        if r["s"]>0 and np.isfinite(own) and own>=0:
            self.own_price_history.append(own)
            self.own_price_history=self.own_price_history[-200:]
        self.last_own_price=own if r["s"]>0 and np.isfinite(own) else np.nan
        self.last_rival_price=min(rival,1000.) if r["o"]>0 and np.isfinite(rival) else np.nan
        self.last_winner=winner

    def _rebuild_dp(self):
        # Two-inventory approximate Bellman program. Future demand is sampled
        # from observed customer covariates (including stocked-out rounds).
        # The future rival distribution is conditional on customer and, for
        # capacity experts, its simulated stock and remaining time. Other
        # experts use recent distributions; the future reactive strategy is
        # not solved as a full dynamic game.
        if len(self.future)<10 or len(self.opponent_history)<10:
            return
        history=self.opponent_history
        p=np.array([r["price"] for r in history])
        ref=np.array([r["ref"] for r in history])
        m=np.array([r["m"] for r in history])
        age=np.array([self.step-r["step"] for r in history])
        rec=self._normalize(.5**(age/22.0))
        good=(p<=500)&(ref>0)
        beta=self._affine(ref[good],p[good],rec[good]) if good.sum()>=10 else 0.0
        # Weight the capacity models according to online forecast skill.
        a=self.expert_weights
        inv=self.strategy_weights.get("inverse_bellman",0.)
        # Map inverse Bellman weight into the capacity component of the
        # DP; the explicit rule is used below if it has been identified.
        inv_rule=self.structure.get("inverse")
        mix=np.array([max(0.,1.-a[4]-a[5]-inv),a[4],a[5]+inv])
        mix=self._normalize(mix)
        # Match the fixed-price detector in the current-round forecast.
        last=history[-5:]
        fixed=(len(last)==5 and self.step-last[-1]["step"]==1
               and last[-1]["step"]-last[0]["step"]==4
               and np.ptp([r["price"] for r in last])<=1e-8)
        if fixed:
            mix=np.array([1.,0.,0.])
        # Eight equally weighted future customer contexts; deterministic
        # subsampling keeps the per-customer runtime low and reproducible.
        n=min(8,len(self.future))
        chosen=[self.future[i] for i in np.linspace(0,len(self.future)-1,n,dtype=int)]
        q=np.asarray([v[0] for v in chosen],dtype=np.float32)
        raw=np.asarray([v[1] for v in chosen],dtype=np.float32)
        ms=np.array([v[2] for v in chosen])
        coarse=self.price_grid[::5]
        # Add exact undercuts of coarse prices and recent representative quotes.
        levels=(np.arange(8)+.5)/8
        extra=self._quantile(p,rec,levels)
        extra=extra[extra<=500]
        if fixed and last[-1]["price"]<=500:
            extra=np.r_[extra,last[-1]["price"]]
        P=np.unique(np.clip(np.r_[coarse,coarse-.01,extra,extra-.01],0,500)).astype(np.float32)
        Q=np.array([self._q_at(row,P) for row in q],dtype=np.float32)
        raw_grid=raw[:,::5]
        # For each sampled buyer, take representative observed rival-price
        # residuals/ratios, preserving the pairing between price and reference.
        reps=[]
        for mi in ms:
            d=(np.log1p(m)-np.log1p(mi))/.55
            w=self._normalize(rec*(.04+np.exp(-.5*d*d)))
            order=np.argsort(p)
            ix=order[np.minimum(np.searchsorted(np.cumsum(w[order]),levels),len(p)-1)]
            reps.append((p[ix],ref[ix]))
        base=np.array([r[0] for r in reps],dtype=np.float32)
        oldref=np.array([r[1] for r in reps],dtype=np.float32)
        if fixed:
            base.fill(last[-1]["price"])
        sample_weights=np.repeat(mix/len(levels),len(levels)).astype(np.float32)
        dp=np.zeros((21,21,21),dtype=np.float32)
        # Time t includes the current customer. Stocks above t are equivalent
        # to t because a customer can purchase at most one unit.
        for t in range(1,21):
            stocks=np.arange(1,t+1)
            si=np.minimum(stocks,t-1); sm=np.minimum(stocks-1,t-1)
            oi=si; om=sm
            v=dp[t-1]
            # Exact monopoly boundary within the same sampled demand model.
            c=v[si,0]-v[sm,0]
            dp[t,1:t+1,0]=v[si,0]+(Q[None,:,:]*(P[None,None,:]-c[:,None,None])).max(axis=-1).mean(axis=-1)
            # Bellman reference for the rival at each simulated (t,o,buyer).
            oc=self.V[t-1,stocks]-self.V[t-1,stocks-1]
            rscore=raw_grid[None,:,:]*(coarse[None,None,:]-oc[:,None,None])
            rref=coarse[np.argmax(rscore,axis=-1)].astype(np.float32)
            # Stationary, ratio, and affine forecast components.
            static=np.broadcast_to(base,(t,n,len(levels)))
            ratio=np.where(base[None,:,:]>500,base[None,:,:],base[None,:,:]*rref[:,:,None]/np.maximum(oldref[None,:,:],5))
            affine=np.where(base[None,:,:]>500,base[None,:,:],base[None,:,:]+beta*(rref[:,:,None]-oldref[None,:,:]))
            if inv_rule is not None and inv>a[5]:
                inv_alpha, inv_offset=inv_rule
                inv_ref=coarse[np.argmax(raw_grid[None,:,:]*(coarse[None,None,:]-inv_alpha*oc[:,None,None]),axis=-1)]
                # The dominant capacity model supplies its future-state center;
                # retain empirical spread from paired observations.
                residual=base-oldref
                residual=residual-np.median(residual,axis=1,keepdims=True)
                affine=np.where(base[None,:,:]>500,base[None,:,:],inv_ref[:,:,None]+inv_offset+residual[None,:,:])
            z=np.clip(np.concatenate([static,ratio,affine],axis=-1),0,1000).astype(np.float32)
            # Demand at the rival quote, interpolated on the $1 grid.
            k=np.minimum(np.floor(z).astype(int),500)
            frac=np.clip(z-k,0,1)
            rows=np.arange(n)[None,:,None]
            qz=(1-frac)*q[rows,k]+frac*q[rows,np.minimum(k+1,500)]
            qz=np.where(z>500,0.,qz).astype(np.float32)
            # All comparisons are vectorized over rival stock, customer and price.
            gt=z[:,:,None,:]>P[None,None,:,None]
            eq=z[:,:,None,:]==P[None,None,:,None]
            A=(np.sum(gt*sample_weights,axis=-1)+.5*np.sum(eq*sample_weights,axis=-1)).astype(np.float32)
            B=(np.sum((~gt&~eq)*(qz*sample_weights)[:,:,None,:],axis=-1)+.5*np.sum(eq*(qz*sample_weights)[:,:,None,:],axis=-1)).astype(np.float32)
            own=A*Q[None,:,:]
            base_v=v[si[:,None],oi[None,:]]
            cost=base_v-v[sm[:,None],oi[None,:]]
            benefit=v[si[:,None],om[None,:]]-base_v
            # V(t,s,o) = V(t-1,s,o) + E max [P(our sale)*(p-cost)
            #                                      + P(rival sale)*benefit]
            score=own[None,:,:,:]*(P[None,None,None,:]-cost[:,:,None,None])+benefit[:,:,None,None]*B[None,:,:,:]
            dp[t,1:t+1,1:t+1]=base_v+score.max(axis=-1).mean(axis=-1)
            if t<20:
                dp[t,t+1:,:t+1]=dp[t,t:t+1,:t+1]
                dp[t,:,t+1:]=dp[t,:,t:t+1]
        if np.isfinite(dp).all():
            self.competitive_V=dp
            self.dp_last_step=self.step
            self.diagnostics["dp_rebuilds"]+=1

    def _costs(self,t,s,o):
        if t<=1 or s<=0:
            return 0.,0.
        base=max(0.,float(self.V[t-1,s]-self.V[t-1,s-1]))
        if o<=0:
            return base,0.
        if self.competitive_V is None:
            # Cold-start fallback: original agent's conservative adjustment.
            return base*(1-.25*min(1.,o/t)),0.
        v=self.competitive_V[t-1]
        cost=max(0.,float(v[s,o]-v[s-1,o]))
        benefit=max(0.,float(v[s,o-1]-v[s,o]))
        return cost,benefit

    def action(self, obs):
        '''
        This function is called every time the agent needs to choose an action by the environment.

        The input 'obs' is a 5 tuple, containing the following information:
        -- new_buyer_covariates: a vector of length 3, containing the covariates of the new buyer.
        -- last_sale: a tuple of length 2. The first element is the index of the agent that made the last sale, if it is NaN, then the customer did not make a purchase. The second element is a numpy array of length n_agents, containing the prices that were offered by each agent in the last sale.
        -- state: a vector of length n_agents, containing the current profit of each agent.
        -- inventories: a vector of length n_agents, containing the current inventory level of each agent.
        -- time_until_replenish: an integer indicating the time until the next replenishment, by which time your (and your opponent's, in part 2) remaining inventory will be reset to the inventory limit.

        The expected output is a single number, indicating the price that you would post for the new buyer.
        '''

        buyer, last_sale, state, inventories, time_until_replenish = obs
        self._process_last_sale(last_sale, state, inventories, time_until_replenish)
        self.step += 1
        buyer = np.asarray(buyer,dtype=float).reshape(3)
        s = max(0,min(20,int(inventories[self.this_agent_number])))
        t = max(1,min(20,int(time_until_replenish)))
        o = max(0,min(20,int(inventories[self.opponent_number])))

        # Predict purchase probabilities using the saved XGBoost model.
        # Keep learning while out of stock, since the opponent's quote remains useful.
        q, raw, q0 = self._demand(buyer)
        static_price = float(self.price_grid[np.argmax(q*self.price_grid)])
        reference = self._reference(raw,t,o)
        f = self._context(buyer,static_price,reference,t,s,o)
        inverse_refs,ema,opp_cost=self._rule_features(raw,t,o)
        self.future.append((q.copy(),raw.copy(),static_price))
        self.future=self.future[-40:]

        # Update two-inventory continuation values at most once per inventory
        # cycle (or on the first round with sufficient observations).
        if self.ENABLE_COMPETITIVE_DP and o>0 and s>0 and (self.competitive_V is None or (t==20 and self.step-self.dp_last_step>=15)):
            self._rebuild_dp()

        cost,benefit=self._costs(t,s,o)
        # Original Bellman reference for our own pricing; no current competitor.
        bellman_score=q*(self.price_grid-cost)
        bellman_price=float(self.price_grid[np.argmax(bellman_score)])
        self.last_buyer=buyer.copy()
        self.last_opponent_stocked=(o>0)
        r=dict(f=f,m=static_price,ref=reference,s=s,o=o,t=t,step=self.step,
               q=q,q0=q0,lag_own=self.last_own_price,lag_rival=self.last_rival_price,
               inverse_refs=inverse_refs,ema=ema,opp_cost=opp_cost,
               lag_win=self.last_winner==self.opponent_number,experts=None,options=None)
        self.prev=r

        # No available inventory: no sale is possible.
        if o<=0:
            return 500.0 if s<=0 else bellman_price

        # Estimate probability of beating the rival using a forecast ensemble.
        experts=self._forecast(f,static_price,reference,inverse_refs,ema,opp_cost)
        x,w=self._mixture(experts)
        r["experts"]=experts
        r["mix"]=(x,w)
        if s<=0:
            return 500.0

        # $1 grid plus exact observed/predicted quotes and one-cent undercuts.
        # Keep candidate prices in the original [0,500] range.
        special=self._quantile(x,w,np.linspace(.01,.99,51))
        recent=np.array([h["price"] for h in self.opponent_history[-24:]])
        special=np.r_[special,recent,reference,bellman_price,static_price]
        special=special[(special>=0)&(special<=500)]
        prices=np.unique(np.clip(np.r_[self.price_grid,special,special-.01],0,500))
        probability=self._q_at(q,prices)
        win_probability,rival_sale=self._competition(q,prices,x,w)

        # Competition-adjusted expected value. Unlike the original 15% floor,
        # the benefit of a rival sale and the opportunity cost of our inventory
        # govern whether discounting is economically sensible.
        core=probability*(prices-cost)
        exact=core*win_probability+benefit*rival_sale
        obj=core[None,:]*win_probability[None,:]**self.risks[:,None]+benefit*rival_sale[None,:]
        options=[]
        for row in obj:
            # When prices are equivalent, prefer the one closest to the
            # Bellman reference instead of an arbitrary low-price argmax.
            ix=np.flatnonzero(row>=np.max(row)-1e-9)
            best=ix[np.argmin(np.abs(prices[ix]-bellman_price))]
            options.append(prices[best])
        if self.ENABLE_EXPANDED_POLICIES:
            # Inventory preservation and monopoly pricing join the original
            # three aggressiveness policies. Counterfactual feedback is
            # explicitly one-step, not an estimate of entire-game rewards.
            preserve=core*win_probability+1.5*benefit*rival_sale
            options.extend([prices[int(np.argmax(preserve))],bellman_price])
        options=np.asarray(options)
        bucket=0 if s/t<.4 else (1 if s/t<.85 else 2)
        arm=0
        # A small preference for the true expected-value rule limits switching
        # due to noisy estimated counterfactual rewards.
        if self.ENABLE_POLICY_LEARNING and self.policy_counts[bucket]>=20:
            prior=np.zeros(self.n_policies); prior[0]=.35
            if self.ENABLE_EXPANDED_POLICIES: prior[3:]=-.35
            arm=int(np.argmax(self.policy_values[bucket]+prior))
        price=float(options[arm])
        if np.max(exact)<=1e-10:
            price=bellman_price
            options[arm]=price
            self.diagnostics["zero_score_fallbacks"]+=1
        # Lookahead is a confidence-gated correction to the chosen policy.
        # Do not credit its long-run effect to any one-step policy arm.
        price=self._strategic_price(prices,exact,price,options,q,x,w,t,s,o)
        r.update(options=options,bucket=bucket,cost=cost,benefit=benefit)
        self.diagnostics["policy_counts"][arm]+=1
        return float(np.clip(price,0,500)) if np.isfinite(price) else bellman_price
