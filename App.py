import streamlit as st
import pandas as pd
import joblib
import pandas_ta as ta
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.stats import linregress
import time
import json
from streamlit_lottie import st_lottie

# Load the pre-trained model
model_filename = 'RandomForestModel.sav'  # Update with your model file name
model = joblib.load(model_filename)
TP_pipdiff = 500e-5  # Take Profit in pip difference
TPSLRatio = 2        # Take Profit to Stop Loss ratio
SL_pipdiff = TP_pipdiff / TPSLRatio  # Stop Loss in pip difference
def get_slope(array):
    y = np.array(array)
    x = np.arange(len(y))
    slope = linregress(x, y)[0]
    return slope


def load_lottie_local(filepath: str):
    with open(filepath, "r") as file:
        return json.load(file)
# Sidebar for navigation
options = st.sidebar.selectbox(
    "Select a section:",
    ["Home", "Data Loading", "Predictions", "Visualizations", "Reports"]
)

if options == "Home":
    st.title("Euro-to-Dollar Exchange Rate Forecasting and Categorization")
    
    
    lottie_file_path = "Animation - 1729404637628.json"  # Replace with your Lottie file path
    lottie_animation = load_lottie_local(lottie_file_path)
    st_lottie(lottie_animation, speed=1, width=700, height=400, key="home_animation")
    
    
    st.write("""
    ### Understanding EURO/USD Exchange Trends

    The EURO/USD exchange rate is one of the most actively traded currency pairs in the forex market. It represents the value of one EURO in terms of US dollars, and fluctuations in this rate can have significant implications for global trade and investment. Analyzing the historical trends of the EURO/USD exchange rate allows traders and investors to identify potential patterns, make informed decisions, and develop effective trading strategies. Factors influencing these trends include economic indicators, interest rates, political events, and market sentiment. By leveraging advanced analytics and machine learning techniques, this application aims to provide insights into future movements of the EURO/USD exchange rate, enabling users to navigate the complexities of the forex market more effectively.
    """)

elif options == "Data Loading":
    st.title("Data Loading")
    
    # Upload CSV file
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            data['ATR'] = data.ta.atr(length=20)
            data['RSI'] = data.ta.rsi()
            data['Average'] = data.ta.midprice(length=1)
            data['MA40'] = data.ta.sma(length=40)
            data['MA80'] = data.ta.sma(length=80)
            data['MA160'] = data.ta.sma(length=160)
            
            back_rolling_n = 6
            data['slopeMA40'] = data['MA40'].rolling(window=back_rolling_n).apply(get_slope, raw=True)
            data['slopeMA80'] = data['MA80'].rolling(window=back_rolling_n).apply(get_slope, raw=True)
            data['slopeMA160'] = data['MA160'].rolling(window=back_rolling_n).apply(get_slope, raw=True)
            data['AverageSlope'] = data['Average'].rolling(window=back_rolling_n).apply(get_slope, raw=True)
            data['RSISlope'] = data['RSI'].rolling(window=back_rolling_n).apply(get_slope, raw=True)
            st.success("File loaded successfully!")
            st.dataframe(data.head())
            
            # Store the data in session state for later use
            st.session_state.data = data
        except pd.errors.EmptyDataError:
            st.error("Error: The uploaded file is empty.")
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")

elif options == "Predictions":
    st.title("Predictions")

    if 'data' in st.session_state:
        data = st.session_state.data
        
        # Compute true labels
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
                        trendcat[line] = 1  # Downtrend
                        break
                    elif ((valueOpenLow <= SL_pipdiff) and (-valueOpenHigh >= TP_pipdiff)):
                        trendcat[line] = 2  # Uptrend
                        break
                    else:
                        trendcat[line] = 0  # No clear trend
                
            return trendcat

        # Assuming your DataFrame has the required columns
        if all(col in data.columns for col in ['Open', 'High', 'Low', 'Close']):
            data['target'] = get_target(16, data)

            # Prepare data for prediction
            features = ['ATR', 'RSI', 'Average', 'MA40', 'MA80', 'MA160',
                        'slopeMA40', 'slopeMA80', 'slopeMA160', 'AverageSlope', 'RSISlope']
            
            if all(feature in data.columns for feature in features):
                predictions = model.predict(data[features])
                st.success("Predictions made successfully!")
                data['Predictions'] = predictions

                # Display DataFrame with true labels and predictions
                st.dataframe(data[['Date', 'Open', 'High', 'Low', 'Close', 'Predictions']])

                # Create a placeholder for the live chart
                live_chart = st.empty()

                # Create lists to store line chart data
                open_values = []
                high_values = []
                low_values = []
                close_values = []
                prediction_values = []

                # Caption for the live chart
                st.markdown("### Live Trend Visualization")
                st.markdown("This chart displays the **Open**, **High**, **Low**, **Close** prices and the model's **Predictions** over time. The predictions indicate potential market trends based on the analysis.")

                # Update the live chart in a loop
                for i in range(len(data)):
                    # Append current values to the lists
                    open_values.append(data['Open'][i])
                    high_values.append(data['High'][i])
                    low_values.append(data['Low'][i])
                    close_values.append(data['Close'][i])
                    prediction_values.append(data['Predictions'][i])

                    # Create a DataFrame for line chart
                    chart_data = pd.DataFrame({
                        'Open': open_values,
                        'High': high_values,
                        'Low': low_values,
                        'Close': close_values,
                        'Predictions': prediction_values
                    }, index=data['Date'][:i + 1])

                    # Show the line chart in the placeholder
                    live_chart.line_chart(chart_data)

                    # Pause to simulate real-time updating
                    time.sleep(0.5)  # Adjust the sleep time as necessary

                # Decision Making based on Predictions
                last_prediction = predictions[-1]
                if last_prediction == 1:
                    st.info("Decision: Consider selling the currency pair as a downtrend is predicted.")
                elif last_prediction == 2:
                    st.info("Decision: Consider buying the currency pair as an uptrend is predicted.")
                else:
                    st.info("Decision: Hold your position as there is no clear trend.")
            else:
                st.error("The uploaded data does not contain the required features for prediction.")
        else:
            st.error("Data must contain 'Open', 'High', 'Low', and 'Close' columns to generate true labels.")
    else:
        st.warning("Please load data in the Data Loading section first.")


elif options == "Visualizations":
    st.title("Visualizations")
    
    if 'data' in st.session_state:
        data = st.session_state.data
        
        # Plot open price and moving averages
        plt.figure(figsize=(14, 4))
        plt.plot(data.index, data['Open'], label='Open Price', color='blue')
        plt.plot(data.index, data['MA40'], label='MA40', linestyle=':', color='orange')
        plt.plot(data.index, data['MA80'], label='MA80', linestyle=':', color='green')
        plt.plot(data.index, data['MA160'], label='MA160', linestyle=':', color='red')
        plt.title('[EUR/USD] Open Price and Moving Averages')
        plt.xlabel('Date')
        plt.ylabel('EUR/USD Price')
        plt.legend()
        plt.gca().xaxis.set_major_locator(mdates.YearLocator())
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        st.pyplot(plt)  # Render plot in Streamlit
        plt.clf()  # Clear figure after displaying

        # Plot RSI
        plt.figure(figsize=(14, 4))
        plt.plot(data.index, data['RSI'], lw=1, color='gray')
        plt.axhline(70, ls='--', color='red')
        plt.axhline(30, ls='--', color='red')
        plt.title('Relative Strength Index (RSI)')
        plt.xlabel('Date')
        plt.ylabel('RSI')
        plt.legend(['RSI'])
        plt.gca().xaxis.set_major_locator(mdates.YearLocator())
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        st.pyplot(plt)  # Render plot in Streamlit
        plt.clf()  # Clear figure after displaying
        
        # Plot the moving average slopes
        plt.figure(figsize=(14, 4))
        plt.plot(data.index, data['slopeMA40'], lw=1, linestyle=':', color='orange', label='Slope MA40')
        plt.plot(data.index, data['slopeMA80'], lw=1, linestyle=':', color='green', label='Slope MA80')
        plt.plot(data.index, data['slopeMA160'], lw=1, linestyle=':', color='red', label='Slope MA160')
        plt.axhline(0, ls='-.', color='black')
        plt.title('Moving Average Slopes')
        plt.xlabel('Date')
        plt.ylabel('Slope')
        plt.legend()
        plt.gca().xaxis.set_major_locator(mdates.YearLocator())
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        st.pyplot(plt)  # Render plot in Streamlit
    else:
        st.error("Data Not Found")

elif options == "Reports":
    st.title("Reports")
    
    # Load accuracy
    Accuracy = joblib.load('Accuracy.sav')  # Update the filename as necessary
    st.write("## Training Accuracy: {:.2f}%".format(Accuracy * 100))
    
    # Load classification report
    ClassificationReport = joblib.load('classification.sav')
    st.write("## Classification Report:")
    st.text(ClassificationReport)
    
    # Display the confusion matrix image
    st.image('confusion_matrix.png', caption='Confusion Matrix', use_column_width=True)

    
