%%writefile stock_app.py
import joblib
import pandas as pd
from fastapi import FastAPI, Query
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="Stock Gainer & Screener API", version="1.1")

# Load trained model and scored dataset at startup
stock_model = joblib.load("stock_gainer_pipeline.joblib")
scored_df = pd.read_csv("StockCVS_Scored_Clustered.csv")

class StockFeatures(BaseModel):
    PE_Ratio: float
    Market_Cap: float
    Revenue_Growth_3Y: float
    Sales_Growth_QoQ: float
    YoY_Quarterly_Sales_Growth: float
    Profit_Growth_QoQ: float
    YoY_Quarterly_Profit_Growth: float
    Operating_Profit: float
    Revenue_Yearly: float
    Promoter_Holding: float
    Change_in_Promoter_Holding: float
    FII_Holding: float
    Change_in_FII_Holding: float
    DII_Holding: float
    Change_in_DII_Holding: float

@app.get("/")
def root():
    return {
        "status": "online",
        "model": "stock_gainer_pipeline.joblib",
        "total_stocks_loaded": len(scored_df)
    }


@app.get("/top-stocks")
def get_top_stocks(
    only_garp: bool = Query(True, description="केवल GARP स्क्रीन पास करने वाले स्टॉक्स दिखाएं"),
    cluster: Optional[str] = Query(None, description="क्लस्टर नाम से फ़िल्टर करें (जैसे: Institutional Blue-Chips)"),
    limit: int = Query(10, ge=1, le=100, description="कितने स्टॉक्स दिखाने हैं")
):
    filtered = scored_df.copy()

    if only_garp:
        filtered = filtered[filtered["Passes_GARP_Screen"] == 1]

    if cluster:
        filtered = filtered[filtered["Cluster_Profile"].str.contains(cluster, case=False, na=False)]

    # Predicted_Gainer_Prob के घटते क्रम में सॉर्ट करें
    filtered = filtered.sort_values(by="Predicted_Gainer_Prob", ascending=False).head(limit)

    cols = [
        "Name", "Price", "PE Ratio", "Market Cap",
        "Revenue Growth % (3 Year)", "Promoter Holding %",
        "Predicted_Gainer_Prob", "Cluster_Profile"
    ]
    return {
        "count": len(filtered),
        "stocks": filtered[cols].to_dict(orient="records")
    }

# पुराना POST एंडपॉइंट: नए स्टॉक का लाइव प्रेडिक्शन करने के लिए
@app.post("/predict-stock")
def predict_stock(stock: StockFeatures):
    row = pd.DataFrame([{
        'PE Ratio': stock.PE_Ratio,
        'Market Cap': stock.Market_Cap,
        'Revenue Growth % (3 Year)': stock.Revenue_Growth_3Y,
        'Sales growth (QoQ)': stock.Sales_Growth_QoQ,
        'YoY last Quarterly Sales Growth': stock.YoY_Quarterly_Sales_Growth,
        'Profit growth QoQ': stock.Profit_Growth_QoQ,
        'YoY last Quarterly Profit Growth': stock.YoY_Quarterly_Profit_Growth,
        'Operating Profit': stock.Operating_Profit,
        'Revenue (Yearly)': stock.Revenue_Yearly,
        'Promoter Holding %': stock.Promoter_Holding,
        'Change in promoter holding': stock.Change_in_Promoter_Holding,
        'FII Holding': stock.FII_Holding,
        'Change in FII holding': stock.Change_in_FII_Holding,
        'DII Holding': stock.DII_Holding,
        'Change in DII holding': stock.Change_in_DII_Holding
    }])

    prob = float(stock_model.predict_proba(row)[0, 1])
    pred = int(stock_model.predict(row)[0])
    passes_garp = (
        0 < stock.PE_Ratio < 25
        and stock.Revenue_Growth_3Y > 15
        and stock.Promoter_Holding > 50
    )

    return {
        "gainer_probability": round(prob, 4),
        "predicted_direction": "Gainer (1)" if pred == 1 else "Non-Gainer (0)",
        "passes_garp_screen": passes_garp
    }