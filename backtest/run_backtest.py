import pandas as pd

df = pd.read_csv("data/processed/model_predictions.csv", low_memory=False)

balance = 10000
initial_balance = balance

position = 0
entry_price = 0

wins = 0
losses = 0
trades = 0

# better reward / risk
stop_loss = 0.004
take_profit = 0.02

base_position_size = 1000

# regime filters
prob_threshold = df["prob_up"].quantile(0.90)
vol_threshold = df["volatility_20"].median()
trend_threshold = df["trend_strength"].median()

for i, row in df.iterrows():

    price = row["close"]

    # ENTRY
    if position == 0:

        if (
            row["prob_up"] > prob_threshold
            and row["volatility_20"] > vol_threshold
            and row["trend_strength"] > trend_threshold
            and row["momentum_5"] > 0
        ):

            position = 1
            entry_price = price

            confidence = row["prob_up"] - 0.5
            position_size = base_position_size * (confidence * 4)

            trades += 1

    # EXIT
    else:

        pnl_pct = (price - entry_price) / entry_price

        if pnl_pct <= -stop_loss:

            pnl = position_size * pnl_pct
            balance += pnl
            losses += 1
            position = 0

        elif pnl_pct >= take_profit:

            pnl = position_size * pnl_pct
            balance += pnl
            wins += 1
            position = 0

        elif row["momentum_5"] < 0:

            pnl = position_size * pnl_pct
            balance += pnl

            if pnl > 0:
                wins += 1
            else:
                losses += 1

            position = 0


print("Initial balance:", initial_balance)
print("Final balance:", balance)
print("Trades:", trades)
print("Wins:", wins)
print("Losses:", losses)

if wins + losses > 0:
    print("Win rate:", wins / (wins + losses))