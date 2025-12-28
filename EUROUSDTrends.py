# In[2]:


import numpy as np
import pandas as pd
import pandas_ta as ta
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import yfinance as yf

from scipy.stats import linregress
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit

import joblib

import warnings
warnings.filterwarnings("ignore")

from IPython.display import clear_output
clear_output()


# # Load online data
# Let's download the historical data of the **EUR/USD** market using **yahoo-finance library** until today's date. The data is stored in a dataframe named `df`.
# 
# The function `download()` takes arguments `tickers` to specify the currency pair to download, `period` to specify the time period to download (in this case, 3000 days), and `interval` to specify the frequency of the data (in this case, daily).

# In[17]:


df = pd.read_csv('UpdatedDataset.csv')
df.head()


# In[18]:


df.shape


# In[19]:


df.columns


# # Create new features
# These lines of code add the following new features to the dataframe `df` that are commonly used in technical analysis for trading predictions. Computations are done with the `pandas_ta` library.
# 
# - **ATR:** Calculates and adds the Average True Range (ATR) indicator to the dataframe. ATR is a measure of volatility and is commonly used to determine the size of a stop loss or take profit level.
# 
# - **RSI:** Calculates and adds the Relative Strength Index (RSI) indicator to the dataframe. RSI is a momentum oscillator that measures the strength of price movements and is commonly used to identify overbought or oversold conditions.
# 
# - **Average:** Calculates and adds the mid-price of the currency pair to the dataframe. The mid-price is the average of the bid and ask prices and can be used as a simple indicator of market sentiment.
# 
# - **MA40:** Calculates and adds the 40-day Simple Moving Average (SMA) indicator to the dataframe. The SMA is a commonly used trend-following indicator that smooths out price movements and can be used to identify trends.
# 
# - **MA80:** Calculates and adds the 80-day SMA indicator to the dataframe.
# 
# - **MA160:** Calculates and adds the 160-day SMA indicator to the dataframe.

# In[20]:


# Get new features
df['ATR'] = df.ta.atr(length=20)
df['RSI'] = df.ta.rsi()
df['Average'] = df.ta.midprice(length=1)
df['MA40'] = df.ta.sma(length=40)
df['MA80'] = df.ta.sma(length=80)
df['MA160'] = df.ta.sma(length=160)

# Plot open price and moving averages
plt.figure(figsize=(14, 4))
plt.plot(df.index, df.Open)
plt.plot(df.index, df.MA40, ls=':')
plt.plot(df.index, df.MA80, ls=':')
plt.plot(df.index, df.MA160, ls=':')
plt.legend(['Open', 'MA40', 'MA80', 'MA160'])
plt.title('[EUR/USD] Open Price and Moving Averages')
plt.xlabel('Date')
plt.ylabel('EUR/USD')
plt.gca().xaxis.set_major_locator(mdates.YearLocator())
plt.show()

# Plot RSI
plt.figure(figsize=(14, 4))
plt.plot(df.index, df.RSI, lw=1, color='gray')
plt.axhline(70, ls='--', color='red')
plt.axhline(30, ls='--', color='red')
plt.legend(['RSI'])
plt.title('Relative Strength Index (RSI)')
plt.xlabel('Date')
plt.ylabel('RSI')
plt.gca().xaxis.set_major_locator(mdates.YearLocator())
plt.show()


# We define now a function `get_slope` that takes an array and returns the slope of a linear regression line fitted to the values in the array. We then use this function to calculate the slopes of the moving averages (MA40, MA80, and MA160), the average price (Average), and the relative strength index (RSI) over a rolling window of 6 periods. Finally, we plot the calculated slopes of the moving averages over time.

# In[45]:


def get_slope(array):
    y = np.array(array)
    x = np.arange(len(y))
    slope = linregress(x, y)[0]
    return slope

# Get slope features
back_rolling_n = 6
df['slopeMA40'] = df['MA40'].rolling(window=back_rolling_n).apply(get_slope, raw=True)
df['slopeMA80'] = df['MA80'].rolling(window=back_rolling_n).apply(get_slope, raw=True)
df['slopeMA160'] = df['MA160'].rolling(window=back_rolling_n).apply(get_slope, raw=True)
df['AverageSlope'] = df['Average'].rolling(window=back_rolling_n).apply(get_slope, raw=True)
df['RSISlope'] = df['RSI'].rolling(window=back_rolling_n).apply(get_slope, raw=True)

# Plot the moving average slopes
plt.figure(figsize=(14, 4))
plt.plot(df.index, df.slopeMA40, lw=1, ls=':', color='orange')
plt.plot(df.index, df.slopeMA80, lw=1, ls=':', color='green')
plt.plot(df.index, df.slopeMA160, lw=1, ls=':', color='red')
plt.axhline(0, ls='-.', color='black')
plt.legend(['slopeMA40', 'slopeMA80', 'slopeMA160'])
plt.gca().xaxis.set_major_locator(mdates.YearLocator())
plt.title('Moving Average Slopes')
plt.xlabel('Year')
plt.ylabel('Slope')
plt.show()
print(df)


# # Define target
# We must now define the target variable for our machine learning model. As predicting actual prices can be very challenging, we will instead classify the trend of the market into three categories. To achieve this, we are using the `get_target` function which takes two arguments: the number of bars to look ahead (barsupfront) and the DataFrame containing our financial data (df).
# 
# The function calculates the highest and lowest values for each bar in the specified range and determines the market's status:
# - There is no clear trend: **class 0**
# - The trend goes down: **class 1**
# - The trend goes up: **class 2**
# 
# Finally, the function assigns the trend category to each data point in the DataFrame as a `target` column. This column will be used as the target variable in our machine learning model to predict the trend of the market.
# 
# **Precision about the parameters:**
# - ***TP_pipdiff***, where TP stands for "Take Profit" is a parameter used in trading to set the distance between a trader's entry price and their profit-taking level. It represents the number of pips (the smallest price movement in the forex market) between the entry price and the profit target. For example, if a trader enters a long position on a currency pair at 1.2000 and sets a take profit pip difference of 50 pips, their profit target would be set at 1.2050. This means that once the price reaches 1.2050, the trader's position will automatically be closed, and they will realize a profit on the trade.
# - ***SL_pipdiff***, where SL stands for "Stop Loss", similar to the previous *TP_pipdiff* is the parameter used to set the distance between a trader's entry price and their stop loss level. It represents the number of pips between the entry price and the level at which the trader's position will automatically be closed to limit potential losses. Here, it is determined by a specific ratio.
# - **TPSLRatio** is the ratio between the two previous parameters and it will depend on the trading strategy and the trader's risk management approach. Some traders may use a 1:1 ratio, which means that the potential profit is equal to the potential loss. Other traders may use a different ratio, such as 1:2 or 1:3, where the potential profit is two or three times greater than the potential loss.
# 
# These parameters can be modified for your own use. I chose them like this but you can try different approaches!

# In[49]:


TP_pipdiff = 500e-5
TPSLRatio = 2
SL_pipdiff = TP_pipdiff / TPSLRatio

def get_target(barsupfront, df):
    length = len(df)
    high = list(df['High'])
    low = list(df['Low'])
    close = list(df['Close'])
    open = list(df['Open'])
    trendcat = [None] * length
    
    for line in range(0, length - barsupfront - 2):
        valueOpenLow = 0
        valueOpenHigh = 0
        for i in range(0, barsupfront + 2):
            value1 = open[line + 1] - low[line + i]
            value2 = open[line + 1] - high[line + i]
            valueOpenLow = max(value1, valueOpenLow)
            valueOpenHigh = min(value2, valueOpenHigh)
            
            if ((valueOpenLow >= TP_pipdiff) and (-valueOpenHigh <= SL_pipdiff)):
                trendcat[line] = 1 # Downtrend
                break
            elif ((valueOpenLow <= SL_pipdiff) and (-valueOpenHigh >= TP_pipdiff)):
                trendcat[line] = 2 # Uptrend
                break
            else:
                trendcat[line] = 0 # No clear trend
                
    return trendcat

df['target'] = get_target(16, df)

print(df.head)
df.columns


# # Check the feature distributions
# We can plot the distribution of the different features to quickly check if there is any abnormalities in the data. It seems to be ok at the moment.

# In[23]:


fig = plt.figure(figsize=(20, 8))
ax = fig.gca()
df_model = df[['ATR', 'RSI', 'Average', 'MA40', 'MA80', 'MA160',
              'slopeMA40', 'slopeMA80', 'slopeMA160',
              'AverageSlope', 'RSISlope', 'target']] 
df_model.hist(ax=ax)
plt.suptitle("Histograms for the different features (and the target)")
plt.tight_layout()
plt.show()


# Let's also check the distribution of RSI within the different target classes. As we can see, the three distributions seem to follow the same pattern, indicating that relying solely on this feature is unlikely to yield accurate predictions. To uncover correlations, we will need to combine it with other features.

# In[24]:


plt.figure(figsize=(6, 3))
df_up = df.RSI[df.target == 2]
df_down = df.RSI[df.target == 1]
df_unclear = df.RSI[df.target == 0]
plt.hist(df_unclear, bins=50, alpha=0.5, label='unclear')
plt.hist(df_down, bins=50, alpha=0.5, label='down')
plt.hist(df_up, bins=50, alpha=0.5, label='up')
plt.title('Distribution of RSI within Target Classes')
plt.xlabel('RSI')
plt.ylabel('Amount')
plt.legend()
plt.show()


# # Splitting features and target
# It is now time to prepare the data for the **KNN classifier**. We will separate the dataframe into X and y, which will respectively contain the features and the targets. It is important to note that we will not be selecting the absolute values of the close, open, high, and low prices. This is because the model would not be able to make accurate predictions based solely on these simple values. Another way to think about it is that if given a random value of the exchange rate of the currency, you would not be able to predict the trend. This is because the trend depends mostly on the past few days together and not on a single value at a given moment. Then, we use the features we previously created.

# In[25]:


df_model = df_model.dropna()
features = ['ATR', 'RSI', 'Average', 'MA40', 'MA80', 'MA160',
            'slopeMA40', 'slopeMA80', 'slopeMA160', 'AverageSlope', 'RSISlope']
X = df_model[features]
y = df_model['target']
X.head()


# # Splitting train and validation sets
# Finally, in order to evaluate the performance of the model, we should train it on a fraction of the data and keep the remaining part for validation. Traditionally, we would take the whole dataset, shuffle it, and randomly select samples for training and validation. However, in our context, the features we created are very similar from one day to another. This is not the case for the targets, which can change from an uptrend to a downtrend for example.
# 
# Therefore, we will keep the first 80% of the data for training and evaluate the model on the 20% most recent records. This way, the model will learn that even if two records of features are very similar, their targets may not necessarily be the same. This also helps us understand why forecasting in trading is a very challenging task.

# In[26]:


split_index = int(0.8 * len(df_model))
X_train, X_valid = X[:split_index], X[split_index:]
y_train, y_valid = y[:split_index], y[split_index:]


# # KNN Classifier
# Let's try with a simple KNN classifier baseline. I have optimized the parameters upstream with a search grid.

# In[27]:


# Fitting and predictions
knn_params = {'n_neighbors': 225,
              'weights': 'uniform',
              'algorithm': 'ball_tree',
              'leaf_size': 30,
              'p': 1,
              'metric': 'minkowski',
              'metric_params': None,
              'n_jobs': 1}

model = KNeighborsClassifier(**knn_params)
model.fit(X_train, y_train)
y_pred_train = model.predict(X_train)
y_pred_valid = model.predict(X_valid)

gambler_pred = np.random.choice([0, 1, 2], len(y_pred_valid))

# Evaluating
train_accuracy = accuracy_score(y_train, y_pred_train)
valid_accuracy = accuracy_score(y_valid, y_pred_valid)
gambler_accuracy = accuracy_score(y_valid, gambler_pred)
base_accuracy = max(df_model.target.value_counts().sort_index() / len(df_model))
print(f"Train accuracy:   {train_accuracy * 100 :.2f}%")
print(f"Valid accuracy:   {valid_accuracy * 100 :.2f}%")
print(f"Gambler accuracy: {gambler_accuracy * 100 :.2f}%")
print("\nRepartition of the classes:")
print(df_model.target.value_counts().sort_index() / len(df_model))
print(f"\n=== Accuracy improvement: {(valid_accuracy - base_accuracy) * 100 :.2f}% ===")


# In[50]:


y_pred_valid


# We can say a few things about this:
# 
# - There is a slight class imbalance, with about 40% of the data belonging to class 0, while 30% belong to class 1 and 2 each.
# - If we were to randomly predict the classes, we would expect a score of roughly 1/3 without class imbalance.
# - Our test accuracy is about 42%, which is better than that of a gambler's predictor. However, by always predicting the most frequent class, we would get an accuracy of 40%. This is why we should look at the percentage gain of the KNN.
# - **This model is not very good, but has still an advantage between 1% and 2%.**
# 
# - **BUT! Although the model may appear to be profitable, it has not undergone any cross-validation. It is possible that its success was due to chance, and we cannot simply assume that it will continue to make money when used in a trading bot.**
# 
# Let's save the model first. We will then perform cross-validation.
# 
# # Save the model
# This is how you save the model to reuse it later.

# In[28]:


filename = 'model.sav'
joblib.dump(model, filename)
loaded_model = joblib.load(filename)


# In[52]:


from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Define a lower-end Random Forest model
rf_params_low_end = {
    'n_estimators': 100,             # Reduce the number of trees to lower model complexity
    'criterion': 'entropy',       
    'max_depth': None,              # Limit the depth of the trees to control overfitting
    'min_samples_split': 5,      # Increase minimum samples required to split a node
    'min_samples_leaf': 4,       # Increase minimum samples required at a leaf node
    'max_features': 'sqrt',      # Keep 'sqrt' for feature selection
    'bootstrap': True,           # Use bootstrapping
    'n_jobs': -1,                # Parallel processing
    'random_state': 42           # Set seed for reproducibility
}

# Initialize and fit the lower-end Random Forest Classifier
rf_model_low_end = RandomForestClassifier(**rf_params_low_end)
rf_model_low_end.fit(X_train, y_train)

# Make predictions on both training and validation sets
y_pred_train_low_end = rf_model_low_end.predict(X_train)
y_pred_valid_low_end = rf_model_low_end.predict(X_valid)

# Evaluate the model's performance
train_accuracy_low_end = accuracy_score(y_train, y_pred_train_low_end)
valid_accuracy_low_end = accuracy_score(y_valid, y_pred_valid_low_end)

# Print the results
print(f"Lower-end Random Forest Train Accuracy: {train_accuracy_low_end * 100:.2f}%")
print(f"Lower-end Random Forest Validation Accuracy: {valid_accuracy_low_end * 100:.2f}%")

# Classification Report
print("\nClassification Report (Validation Set):")
classification = classification_report(y_valid, y_pred_valid_low_end)

# Confusion Matrix
conf_matrix = confusion_matrix(y_valid, y_pred_valid_low_end)

# Create a DataFrame for better visualization with dynamic index and columns
conf_matrix_df = pd.DataFrame(conf_matrix, 
                               index=[f'Actual {i}' for i in range(conf_matrix.shape[0])], 
                               columns=[f'Predicted {i}' for i in range(conf_matrix.shape[1])])

# Display the confusion matrix as a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix_df, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()

# Save the accuracy (if needed)
joblib.dump(train_accuracy_low_end, 'Accuracy.sav')
joblib.dump(classification, 'classification.sav')


# In[44]:


filename = 'RandomForestModel.sav'
joblib.dump(rf_model_low_end, filename)
loaded_model = joblib.load(filename)


# In[ ]:


get_ipython().system('jupyter nbconvert --to script EUROUSDTrends.ipynb')

