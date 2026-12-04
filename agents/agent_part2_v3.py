import os
import pickle
import numpy as np
import pandas as pd

"""
Part 2 agent (v3): capacity-aware pricing against one competitor.

A customer buys from the cheapest stocked seller whose price is <= their value (exact ties split 50/50).
With R = the rival's (unknown) price and q(p) = P(value >= p | covariates):

    P(I sell | p)     = q(p) * A(p),        A(p) = P(R > p) + 0.5 P(R = p)
    P(rival sells | p) = B(p)            = E[ q(R) ; R < p ] + 0.5 E[ q(R) ; R = p ]

Two-seller dynamic program over (time left, my stock s, rival stock o):

    V_t(s,o) = V_{t-1}(s,o) + E_x max_p [ q A (p - dS) + B * dO ]
    dS = V_{t-1}(s,o) - V_{t-1}(s-1,o)   value of one of MY units (opportunity cost)
    dO = V_{t-1}(s,o-1) - V_{t-1}(s,o)   what I gain when the RIVAL loses a unit
                                         (the rival selling out turns me into a monopolist)

So the agent (a) undercuts the rival's forecast price exactly instead of on a $5 grid,
(b) holds back and lets the rival sell when the rival is close to selling out and my
units are worth more later, and (c) prices as a monopolist when the rival has no stock.

Rival forecast: several simple models are scored online by their one-step-ahead log
predictive density on the rival's actual prices; the best-scoring one is used.
  hist  : recency-weighted past rival prices (fixed / slowly moving rivals)
  follow: my last price + its past offsets from my price (undercutters / followers)
  react : its last price * its past step ratios, given whether it sold last round
          (rivals that raise after a sale and cut after a miss)
Each with a tight, medium or wide smoothing bandwidth.
"""

GRID = np.linspace(0, 500, 101)
EPS = 0.01              # undercut step
WINDOW = 60             # rival observations kept
SCORE_WINDOW = 20       # rounds used to score the forecast models
BANDWIDTHS = (0.15, 2.0, 6.0)
DP_BW = 3.0             # smoothing of the rival price distribution inside the DP
GH_NODES, GH_W = np.polynomial.hermite_e.hermegauss(5)
GH_W = GH_W / GH_W.sum()
N_TYPES = 60            # customers used to average over in the DP
FLOOR = 0.8             # vs. follower rivals: never price below this fraction of my monopoly price
COLS = ['Covariate1', 'Covariate2', 'Covariate3']


class Agent(object):
    def __init__(self, agent_number, params={}):
        self.me = agent_number
        self.opp = 1 - agent_number
        self.project_part = params['project_part']
        self.T = int(params.get('inventory_replenish', 20))

        base = os.path.join(os.path.dirname(__file__), 'helper_files_here')
        with open(os.path.join(base, 'xgb_model.pkl'), 'rb') as f:
            self.model = pickle.load(f)
        self.V_mono = np.load(os.path.join(base, 'bellman_values_xgb.npy'))

        # demand of a representative customer sample, for the DP
        X = np.load(os.path.join(base, 'customer_sample.npy'))[:N_TYPES]
        self.dp_prices = np.unique(np.clip(np.concatenate([GRID, GRID - EPS]), 0, None))
        self.Qdp = self._q_many(X, self.dp_prices)                       # (N, P)
        self.Qgrid = self.Qdp[:, np.searchsorted(self.dp_prices, GRID)]   # (N, G)
        self.on_grid = np.isin(self.dp_prices, GRID)
        self.V = None          # duopoly values V[t, s, o]
        self.V_key = None

        # rival history (only rounds in which the rival had stock)
        self.r = []            # rival price
        self.m_prev = []       # my price in the round before (what a follower reacts to)
        self.r_prev = []       # rival price in the round before (nan if unknown)
        self.w_prev = []       # did the rival sell in the round before
        self.p0_hist = []      # static revenue-maximising price of the customer the rival priced for
        self.p0_last = None    # ... of the customer in the last round
        self.p0_now = None     # ... of the current customer
        self.scores = {}       # model -> list of recent log scores

        self.my_last = None
        self.opp_last = None
        self.opp_won_last = False
        self.prev_opp_inv = None

    # ------------------------------------------------------------------ demand
    def _q_many(self, X, prices):
        X = np.asarray(X, dtype=float)
        f = pd.DataFrame(np.repeat(X, len(prices), axis=0), columns=COLS)
        f['price_item'] = np.tile(prices, len(X))
        return self.model.predict_proba(f)[:, 1].reshape(len(X), len(prices))

    def _q(self, buyer, prices):
        f = pd.DataFrame(np.tile(np.asarray(buyer, dtype=float), (len(prices), 1)), columns=COLS)
        f['price_item'] = prices
        return self.model.predict_proba(f)[:, 1]

    # --------------------------------------------------------- rival forecasts
    def _model_samples(self, name, k):
        """Samples (values, weights) predicting rival price number k from data before k.
        k == len(self.r) means: predict the upcoming price."""
        if k < 2:
            return None
        lo = max(0, k - WINDOW)
        idx = np.arange(lo, k)
        r = np.asarray(self.r[lo:k])
        age = (k - 1 - idx).astype(float)
        if name.startswith('hist'):
            hl = 3.0 if name == 'hist_fast' else 15.0
            return r, 0.5 ** (age / hl)
        if name == 'follow':
            m_now = self.m_prev[k] if k < len(self.r) else self.my_last
            mp = np.asarray(self.m_prev[lo:k])
            ok = ~np.isnan(mp)
            if m_now is None or np.isnan(m_now) or ok.sum() < 3:
                return None
            return np.clip(m_now + (r - mp)[ok], 0, None), (0.5 ** (age / 10.0))[ok]
        if name == 'cust':
            # rival prices each customer relative to that customer's willingness to pay
            p_now = self.p0_hist[k] if k < len(self.r) else self.p0_now
            p0 = np.asarray(self.p0_hist[lo:k])
            ok = ~np.isnan(p0) & (p0 > 0)
            if p_now is None or np.isnan(p_now) or ok.sum() < 3:
                return None
            return np.clip(p_now * r[ok] / p0[ok], 0, 500), (0.5 ** (age / 15.0))[ok]
        if name == 'react':
            if k < len(self.r):
                r_now, w_now = self.r_prev[k], self.w_prev[k]
            else:
                r_now, w_now = self.opp_last, self.opp_won_last
            rp = np.asarray(self.r_prev[lo:k])
            wp = np.asarray(self.w_prev[lo:k])
            ok = (~np.isnan(rp)) & (rp > 0)
            if r_now is None or np.isnan(r_now) or ok.sum() < 3:
                return None
            same = ok & (wp == w_now)
            use = same if same.sum() >= 2 else ok
            return np.clip(r_now * r[use] / rp[use], 0, None), (0.5 ** (age / 10.0))[use]
        return None

    MODELS = ('hist_slow', 'hist_fast', 'follow', 'react', 'cust')

    def _score_new_observation(self):
        """Score every (model, bandwidth) on the rival price just observed."""
        k = len(self.r) - 1
        x = self.r[k]
        for name in self.MODELS:
            smp = self._model_samples(name, k)
            for bw in BANDWIDTHS:
                key = (name, bw)
                if smp is None:
                    ll = np.nan
                else:
                    v, w = smp
                    w = w / w.sum()
                    dens = np.dot(w, np.exp(-0.5 * ((x - v) / bw) ** 2) / (bw * 2.5066))
                    ll = np.log(dens + 1e-4)          # floor = a little mass on surprises
                lst = self.scores.setdefault(key, [])
                lst.append(ll)
                if len(lst) > SCORE_WINDOW:
                    lst.pop(0)

    def _best_model(self):
        best, best_s = ('hist_slow', BANDWIDTHS[1]), -np.inf
        for key, lst in self.scores.items():
            a = np.asarray(lst)
            if len(a) < 4 or np.isnan(a).any():
                continue
            s = a.mean()
            if s > best_s:
                best, best_s = key, s
        return best

    def _forecast(self):
        """Discrete distribution (support z, weights w) of the rival's upcoming price."""
        name, bw = self._best_model()
        smp = self._model_samples(name, len(self.r))
        if smp is None:
            smp = (np.asarray(self.r[-WINDOW:]), 0.5 ** (np.arange(len(self.r[-WINDOW:]))[::-1] / 15.0))
            bw = BANDWIDTHS[1]
        v, w = smp
        w = w / w.sum()
        z = (v[:, None] + bw * GH_NODES[None, :]).ravel()
        ww = (w[:, None] * GH_W[None, :]).ravel()
        z = np.round(np.clip(z, 0, 500), 2)
        z, inv = np.unique(z, return_inverse=True)
        return z, np.bincount(inv, weights=ww)

    # ------------------------------------------------------- duopoly program
    def _rival_grid_dist(self):
        """Stationary rival price distribution on GRID (for the DP)."""
        n = min(len(self.r), WINDOW)
        x = np.asarray(self.r[-n:])
        w = 0.5 ** (np.arange(n)[::-1] / 15.0)
        w /= w.sum()
        dens = np.exp(-0.5 * ((GRID[:, None] - x[None, :]) / DP_BW) ** 2) @ w
        return dens / dens.sum()

    def _solve_dp(self, s_max, o_max):
        f = self._rival_grid_dist()
        key = (s_max, o_max, tuple(np.round(f, 3)))
        if self.V is not None and key == self.V_key:
            return
        # my candidate prices: the grid, plus "just under" every rival price that has real mass
        use = self.on_grid | np.isin(np.round(self.dp_prices + EPS, 2), GRID[f > 1e-3])
        P = self.dp_prices[use]
        Q = self.Qdp[:, use]
        # A(p) for my candidate prices vs rival on GRID
        gt = (GRID[None, :] > P[:, None]).astype(float)
        eq = np.isclose(GRID[None, :], P[:, None]).astype(float)
        A = (gt + 0.5 * eq) @ f                                            # (P,)
        # B_x(p): rival sells to customer x when my price is p
        fq = self.Qgrid * f[None, :]                                       # (N, G)
        lt = (GRID[None, :] < P[:, None] - 1e-9).astype(float)
        B = (fq @ (lt + 0.5 * eq).T).astype(np.float32)                    # (N, P)
        AQ = (A[None, :] * Q).astype(np.float32)                           # (N, P)
        AQP = AQ * P[None, :].astype(np.float32)
        QP = Q * P[None, :]
        Qm = Q

        T = self.T
        V = np.zeros((T + 1, s_max + 1, o_max + 1))
        for t in range(1, T + 1):
            Vp = V[t - 1]
            for s in range(1, s_max + 1):
                dS = Vp[s, :] - Vp[s - 1, :]                               # (O,)
                # rival out of stock: monopoly
                V[t, s, 0] = Vp[s, 0] + np.max(QP - dS[0] * Qm, axis=1).mean()
                if o_max >= 1:
                    dO = Vp[s, :-1] - Vp[s, 1:]                            # gain when rival o -> o-1
                    obj = (AQP[None] - dS[1:, None, None].astype(np.float32) * AQ[None]
                           + dO[:, None, None].astype(np.float32) * B[None])  # (O-1, N, P)
                    V[t, s, 1:] = Vp[s, 1:] + obj.max(axis=2).mean(axis=1)
        self.V, self.V_key = V, key

    # ---------------------------------------------------------- bookkeeping
    def _process_last_sale(self, last_sale, inventories):
        winner, prices = last_sale
        opp_price = prices[self.opp]
        my_price = prices[self.me]
        opp_had_stock = self.prev_opp_inv is not None and self.prev_opp_inv > 0
        if opp_had_stock and opp_price is not None and np.isfinite(opp_price):
            self.r.append(float(opp_price))
            self.m_prev.append(np.nan if self.my_last is None else self.my_last)
            self.r_prev.append(np.nan if self.opp_last is None else self.opp_last)
            self.w_prev.append(self.opp_won_last)
            self.p0_hist.append(np.nan if self.p0_last is None else self.p0_last)
            if len(self.r) > 3 * WINDOW:
                for lst in (self.r, self.m_prev, self.r_prev, self.w_prev, self.p0_hist):
                    del lst[:WINDOW]
            self._score_new_observation()
            self.opp_last = float(opp_price)
        else:
            self.opp_last = None
        self.opp_won_last = bool(winner == self.opp)
        if my_price is not None and np.isfinite(my_price):
            self.my_last = float(my_price)
        self.prev_opp_inv = int(inventories[self.opp])

    # ---------------------------------------------------------------- action
    def action(self, obs):
        buyer, last_sale, state, inventories, time_until_replenish = obs
        self._process_last_sale(last_sale, inventories)
        q_grid = self._q(buyer, GRID)
        self.p0_now = float(GRID[int(np.argmax(q_grid * GRID))])
        price = self._decide(buyer, inventories, time_until_replenish, q_grid)
        self.p0_last = self.p0_now
        return price

    def _decide(self, buyer, inventories, time_until_replenish, q_grid):

        s = int(inventories[self.me])
        o = int(inventories[self.opp])
        t = max(1, min(self.T, int(time_until_replenish)))
        if s <= 0:
            return 500.0

        have_rival_info = len(self.r) >= 2
        if o > 0 and have_rival_info:
            # refresh the duopoly values at the start of each inventory cycle (or if stale/too small)
            if (self.V is None or t == self.T or self.V.shape[1] <= s or self.V.shape[2] <= o):
                self._solve_dp(max(s, 1), max(o, 1))
            Vt = self.V[t - 1]
            dS = Vt[s, o] - Vt[s - 1, o]
            dO = Vt[s, o - 1] - Vt[s, o]

            z, w = self._forecast()
            cand = np.unique(np.clip(np.concatenate([GRID, z, z - EPS]), 0, 500))
            qc = self._q(buyer, cand)
            gt = (z[None, :] > cand[:, None] + 1e-9)
            eq = np.abs(z[None, :] - cand[:, None]) <= 1e-9
            lt = (z[None, :] < cand[:, None] - 1e-9)
            A = (gt + 0.5 * eq).astype(float) @ w
            qz = qc[np.searchsorted(cand, z)]
            B = (lt + 0.5 * eq).astype(float) @ (w * qz)
            score = qc * A * (cand - dS) + dO * B
            if self._best_model()[0] == 'follow':
                # a follower copies my price next round: undercutting it just starts a price war,
                # so never go below a fraction of what I would charge as a monopolist
                pm = GRID[int(np.argmax(q_grid * (GRID - dS)))]
                score = np.where(cand >= FLOOR * pm, score, -np.inf)
            return float(cand[int(np.argmax(score))])

        # rival sold out (or nothing known yet): monopoly pricing
        if o <= 0 and self.V is not None and self.V.shape[1] > s:
            dS = self.V[t - 1, s, 0] - self.V[t - 1, s - 1, 0]
        else:
            dS = self.V_mono[t - 1, s] - self.V_mono[t - 1, s - 1]
        return float(GRID[int(np.argmax(q_grid * (GRID - dS)))])
