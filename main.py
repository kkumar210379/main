import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')



class StockAnalyzer:
    def __init__(self,symbol , period='1y'):
        """
        Initialize the stock analyzer
        Args: symbol(str) (eg : 'AAPL' , 'GOOGL')
        period (str): Data period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
        """
        self.ticker = symbol
        self.period = period
        return
    def get_stock_data(self):
        
        try:
           yticker = yf.Ticker(self.ticker)
           self.data = yticker.history(period=self.period)
           print(f"{'*'*30}The ticker to analyze is {self.ticker}{'*'*30}")
           print(f"Successfully Fetched data {len(self.data)}")
           return True
        except Exception as e:
            print(f"Failed to get the data:{e}")
            return False
        
    def stock_tech_analysis(self):
        """
        Do Tech Analsis for the stock
        1) Find the Gain_Loss for the period RSI
        RSI = 100 - 1/(1 + RS)
        RS = Average Gain/Average Loss 
        """
        
        df = self.data.copy()
        
        # Moving Averages
        df['MA_5'] = df['Close'].rolling(window=5).mean()
        df['MA_10'] = df['Close'].rolling(window=10).mean()
        df['MA_20'] = df['Close'].rolling(window=20).mean()
        df['MA_50'] = df['Close'].rolling(window=50).mean()
        
        ##RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain/loss
        df['RSI'] = 100 - (100 / (1 + rs))

        ##Bollinger Bands
        
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        df['BB_Upper'] = df['Close'].rolling(window=20).mean() + (df['Close'].rolling(window=20).std())*2
        df['BB_Lower'] = df['Close'].rolling(window=20).mean() - (df['Close'].rolling(window=20).std())*2
        
        # MACD
        exp1 = df['Close'].ewm(span=12).mean()
        exp2 = df['Close'].ewm(span=26).mean()
        df['MACD'] = exp1 - exp2
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
        
        
        ##Price Change
        df['PriceChange'] = df['Close'].pct_change()
        df['PriceChange_1d'] = df['Close'].shift(-1) - df['Close']
        
        ##Volatility
        df['Volatility'] = df['Close'].rolling(window=20).std()

        # Volume indicators
        df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']

        self.processed_data = df
        print("Technical indicators calculated successfully")

    def get_summary_stats(self):
        """
        Print summary of technical indicators for the stock
        """
        print(f"\n=== {self.ticker} Summary Statistics ===")
        print(f"Current Price: ${self.processed_data['Close'].iloc[-1]:.2f}")
        print(f"52 Week High: ${self.processed_data['Close'].max():.2f}")
        print(f"52 Week Low: ${self.processed_data['Close'].min():.2f}")
        print(f"Average Volume: {self.processed_data['Volume'].mean():.0f}")
        print(f"Current RSI: {self.processed_data['RSI'].iloc[-1]:.2f}")
        print(f"Average Volume: {self.processed_data['Volume'].mean():.0f}")
        print(f"20-Day Volatility: {self.processed_data['Volatility'].iloc[-1]:.4f}")

        returns = self.processed_data['PriceChange'].dropna()
        print(f"Average Daily Return {returns.mean()*100:.2f}%")
        print(f"Daily Volatility Return {returns.std()*100:.2f}%")

    def visualize_data(self):
        """
        Comprehensive Visualization of Stock Technical Analysis
        """
        fig , axes = plt.subplots(2 , 2 , figsize = (15,12))
        fig.suptitle(f"Stock Analysis for {self.ticker}")
        axes[0, 0].plot(self.processed_data.index, self.processed_data['Close'], label='Close Price', linewidth=2)
        axes[0, 0].plot(self.processed_data.index, self.processed_data['MA_20'], label='MA 20', alpha=0.9)
        axes[0, 0].plot(self.processed_data.index, self.processed_data['MA_50'], label='MA 50', alpha=0.7)
        axes[0, 0].fill_between(self.processed_data.index, self.processed_data['BB_Upper'],self.processed_data['BB_Lower'], 
                                label='Bollinger Bands', alpha=0.2)
        axes[0, 0].set_title('Price and Moving Averages')
        
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.7)
        
        axes[0, 1].plot(self.processed_data.index, self.processed_data['RSI'], color='purple')
        axes[0, 1].axhline(y=70, color='r', linestyle='--', alpha=0.7, label='Overbought (70)')
        axes[0, 1].axhline(y=30, color='g', linestyle='--', alpha=0.7, label='Oversold (30)')
        #axes[0, 1].plot(self.processed_data.index, self.processed_data['PriceChange'], label='Delta Price', linewidth=2)
        axes[0, 1].set_title('RSI (Relative Strength Index)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.7)
        
        # MACD
        axes[1, 0].plot(self.processed_data.index, self.processed_data['MACD'], label='MACD', color='blue')
        axes[1, 0].plot(self.processed_data.index, self.processed_data['MACD_Signal'], label='Signal', color='red')
        axes[1, 0].bar(self.processed_data.index, self.processed_data['MACD_Histogram'], 
                      alpha=0.3, label='Histogram')
        axes[1, 0].set_title('MACD')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Volume
        axes[1, 1].bar(self.processed_data.index, self.processed_data['Volume'], alpha=0.6)
        axes[1, 1].plot(self.processed_data.index, self.processed_data['Volume_MA'], 
                       color='red', label='Volume MA')
        axes[1, 1].set_title('Volume')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        fig.savefig('plot.png')
    
    def train_ml_feature(self):
        df = self.processed_data
        df_clean = df.dropna()
        features = ['Open', 'High', 'Low', 'Volume','MA_5', 'MA_10', 'MA_20', 'MA_50','RSI', 'MACD', 'MACD_Signal','Volatility', 'Volume_Ratio']

        X = df_clean[features]
        y = df_clean['PriceChange_1d']
        return X,y
    
    def train_models(self):
        X , y = self.train_ml_feature()

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Initialize models
        
        models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
        }
        results = {}
        
        for name , model in (models.items()):
            if (name == 'Linear Regression'):
                model.fit(X_train_scaled , y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train,y_train)
                y_pred = model.predict(X_test)
            mse = mean_squared_error(y_test , y_pred)
            r2 = r2_score(y_test , y_pred)
            
            results[name] =  {'model' : model,
                              'mse' : mse,
                              'r2' : r2,
                              'prediction' : y_pred
                              }
            print(f"\n{name}Results:")
            print(f"Mean Squared Error :{mse}")
            print(f"R2 Score :{r2:.6f}")

        self.models = results
        self.scaler = scaler
        self.X_test = X_test
        self.y_test = y_test

        return results

    def predict_future(self):
        """Predict future price movements"""
        features = ['Open', 'High', 'Low', 'Volume','MA_5', 'MA_10', 'MA_20', 'MA_50','RSI', 'MACD', 'MACD_Signal','Volatility', 'Volume_Ratio']

        recent_data = self.processed_data.tail(1)
        current_price = recent_data['Close'].iloc[0]
        X_recent = recent_data[features]
        print(f"\nPredictions for {self.ticker} (Current price: ${current_price:.2f}):")
        print("-" * 50)

        for model_name, model_data in self.models.items():
            if model_name == 'Linear Regression':
                X_recent_scaled = self.scaler.transform(X_recent)
                prediction = model_data['model'].predict(X_recent_scaled)[0]
            else:
                prediction = model_data['model'].predict(X_recent)[0]
            
            predicted_price = current_price + prediction
            direction = "📈" if prediction > 0 else "📉"
            
            print(f"{model_name}:")
            print(f"  Predicted change: ${prediction:.2f} {direction}")
            print(f"  Predicted price: ${predicted_price:.2f}")
            print(f"  Expected return: {(prediction/current_price)*100:.2f}%\n")




def main():
    # Initialize analyzer
    analyzer = StockAnalyzer("TSLA", period="1y")  # Tesla stock, 1 year of data
    
    # Fetch and process data
    if analyzer.get_stock_data():
        analyzer.stock_tech_analysis()
        analyzer.get_summary_stats()
        analyzer.visualize_data()
        
        # Train models and make predictions
        analyzer.train_models()
        analyzer.predict_future()

if __name__ == "__main__":
    main()
