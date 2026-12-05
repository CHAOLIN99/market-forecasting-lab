# Final Project Proposal: Predicting Next-Day Stock Returns with Deep Learning

**Author:** Wei Cheng Chao (individual project)

**1. Problem.** I will predict the next-day return of five tech stocks (META, NVDA, AMD, MSFT, QCOM). This is a supervised regression problem. It is interesting because daily stock moves are mostly noise, so even a simple "tomorrow equals today" guess is hard to beat. Past work has used classical models like ARIMA and tree-based models, and more recently LSTMs, which some studies found work better. However, many of those gains disappear under strict testing, so I want to test this honestly.

**2. Deep learning approach.** I will build recurrent neural networks (RNN, LSTM, and bidirectional LSTM) in PyTorch. Each model will look at the last 7 trading days of features and predict tomorrow's return. I will compare them against simple baselines and classical models like Ridge regression and XGBoost, and experiment with different network sizes, window lengths, and features.

**3. Data.** All data is free and already available. Daily stock prices come from Yahoo Finance (2000 to present), and economic indicators such as interest rates and the VIX come from the Federal Reserve (FRED). I will turn the raw prices into about 35 features, such as recent returns, moving averages, and volatility, using only information available on each day so the model cannot see the future.

**4. Training.** I will train on data from 2000–2024 and test on 2025 onward, using the end of the training period for validation. Models will train with the Adam optimizer and early stopping to limit overfitting, on a GPU on the BYU supercomputer. I will measure prediction error (RMSE) and how often each model gets the direction right, and check whether the networks beat the simple baselines.
