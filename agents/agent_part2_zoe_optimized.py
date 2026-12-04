import random
import pickle
import os
import numpy as np
import pandas as pd


'''
This template serves as a starting point for your Part 1 agent.
'''


class Agent(object):
    def __init__(self, agent_number, params={}):
        self.this_agent_number = agent_number  # index for this agent
        
        self.project_part = params['project_part'] 

        ### starting remaining inventory and inventory replenish rate are provided
        ## every time the inventory is replenished, it is set to the inventory limit
        ## the inventory_replenish rate is how often the inventory is replenished
        ## inventory is reset to a uniformly random integer from 7 to 20 every 20 customers.
        self.remaining_inventory = params['inventory_limit']
        self.inventory_replenish = params['inventory_replenish']

        self.opponent_number = 1 - agent_number
        self.opponent_prices = []

        ### useful if you want to use a more complex price prediction model
        ### do not rename agent_part1.py or the helper_files_here folder
        ### complications: pickle works with any machine learning models defined in sklearn, xgboost, etc.
        ### custom classes must also be importable when the saved model is loaded
        ### refer to 'model_training/purchase_model_baseline.ipynb' for a quick tutorial on how to use pickle
        self.filename = os.path.join(os.path.dirname(__file__), 'helper_files_here', 'xgb_model.pkl')
        with open(self.filename, 'rb') as file:
            self.trained_model = pickle.load(file)
        self.price_grid = np.linspace(0, 500, 101)  # Baseline grid.

        self.V = np.load(os.path.join(os.path.dirname(__file__), "helper_files_here","bellman_values_xgb.npy") ##
)

    def _process_last_sale(
            self, 
            last_sale,
            state,
            inventories,
            time_until_replenish
        ):
        '''
        This function updates your internal state based on the last sale that occurred.
        This template shows you several ways you can keep track of important metrics.
        '''
        ### keep track of who, if anyone, the customer bought from
        did_customer_buy_from_me = (last_sale[0] == self.this_agent_number)

        ### keep track of the prices that were offered in the last sale
        my_last_prices = last_sale[1][self.this_agent_number]
        opponent_last_price = last_sale[1][self.opponent_number]

        if np.isfinite(opponent_last_price):
            self.opponent_prices.append(float(opponent_last_price))

        if len(self.opponent_prices) > 20:
            self.opponent_prices.pop(0)

        ### keep track of the profit for this agent after the last sale
        my_current_profit = state[self.this_agent_number]

        ### keep track of the inventory levels after the last sale
        self.remaining_inventory = inventories[self.this_agent_number]

        ### keep track of the time until the next replenishment
        time_until_replenish = time_until_replenish

        ### TODO - add your code here to potentially update your pricing strategy 
        ### based on what happened in the last round
        pass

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

        # Get current customer and inventory information
        buyer, last_sale, state, inventories, time_until_replenish = obs
        if last_sale is not None:
            self._process_last_sale(last_sale, state, inventories, time_until_replenish)

        s = int(inventories[self.this_agent_number])
        t = max(1, min(20, int(time_until_replenish)))

        if s <= 0:
            return 500.0

        # Prepare customer features for every possible price
        features = pd.DataFrame(
            np.tile(buyer, (len(self.price_grid), 1)),
            columns=["Covariate1", "Covariate2", "Covariate3"]
        )

        features["price_item"] = self.price_grid

        # Predict purchase probabilities using XGBoost
        probability = self.trained_model.predict_proba(features)[:, 1]

        # Bellman: future value lost when selling one item
        opportunity_cost = self.V[t-1, s] - self.V[t-1, s-1]

        # Choose the price maximizing adjusted expected revenue
        score = probability * (self.price_grid - opportunity_cost)
        best_price = float(self.price_grid[np.argmax(score)])


        opponent_inventory = inventories[self.opponent_number]

        if opponent_inventory > 0 and len(self.opponent_prices) >= 10:

            recent = np.array(self.opponent_prices[-20:])

            # Candidate prices based on opponent behavior
            candidate_prices = np.concatenate([
                [np.mean(recent) - 1],
                np.quantile(recent, [0.25, 0.50, 0.75]) - 1
            ])

            # Only consider profitable discounts
            candidate_prices = np.unique([
                p for p in candidate_prices
                if opportunity_cost < p < best_price
            ])

            def win_probability(price):
                return (
                    np.mean(recent > price)
                    + 0.5 * np.mean(recent == price)
                )

            original_q = probability[np.argmax(score)]

            original_value = (
                original_q
                * win_probability(best_price)
                * (best_price - opportunity_cost)
            )

            best_candidate_value = original_value
            best_candidate_price = best_price

            for price in candidate_prices:

                candidate_features = features.iloc[[0]].copy()
                candidate_features["price_item"] = price

                q = self.trained_model.predict_proba(
                    candidate_features
                )[0, 1]

                expected_value = (
                    q
                    * win_probability(price)
                    * (price - opportunity_cost)
                )

                if expected_value > best_candidate_value:
                    best_candidate_value = expected_value
                    best_candidate_price = price

            # Discount only when predicted value improves by 10%
            if best_candidate_value > original_value * 1.10:
                best_price = best_candidate_price

        return float(max(0, best_price))

       