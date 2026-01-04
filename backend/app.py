from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import io
from datetime import datetime

app = Flask(__name__)
CORS(app)  # Allows frontend to talk to backend

@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        content = file.read()
        df = pd.read_csv(io.BytesIO(content))
        
        # Basic validation
        required_cols = ['Date', 'Category', 'Amount']
        if not all(col in df.columns for col in required_cols):
            return jsonify({'error': f'Missing required columns: {required_cols}'}), 400
        
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')
        df = df.dropna(subset=['Date', 'Amount'])  # Clean bad rows
        
        df['YearMonth'] = df['Date'].dt.strftime('%Y-%m')
        months = sorted(df['YearMonth'].unique())
        
        if len(months) < 1:
            return jsonify({'error': 'No valid data'}), 400
        
        current_month = months[-1]
        current_df = df[df['YearMonth'] == current_month]
        historical_df = df[df['YearMonth'] != current_month]
        
        anomalies = detect_anomalies(current_df, historical_df)
        
        # Sort: High > Medium > Low, then by Amount descending
        severity_order = {'High': 3, 'Medium': 2, 'Low': 1}
        anomalies.sort(key=lambda x: (-severity_order.get(x['severity'], 0), -x['data']['Amount']))
        
        return jsonify({'anomalies': anomalies})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def detect_anomalies(current_df, historical_df):
    anomalies = []
    
    # Category stats from historical data
    cat_stats = pd.DataFrame()
    overall_mean = overall_std = 0
    if not historical_df.empty:
        cat_stats = historical_df.groupby('Category')['Amount'].agg(['mean', 'max']).round(2)
        overall_mean = historical_df['Amount'].mean()
        overall_std = historical_df['Amount'].std()
    
    # 1. New categories (High severity)
    historical_cats = set(historical_df['Category'].unique()) if not historical_df.empty else set()
    current_cats = set(current_df['Category'].unique())
    new_cats = current_cats - historical_cats
    
    for cat in new_cats:
        rows = current_df[current_df['Category'] == cat]
        for idx, row in rows.iterrows():
            anomalies.append({
                'row_index': int(idx),
                'data': row.to_dict(),
                'explanation': f"New category '{cat}' not seen in historical months",
                'severity': 'High'
            })
    
    # 2. Check each transaction in current month
    for idx, row in current_df.iterrows():
        amount = row['Amount']
        cat = row['Category']
        explanations = []
        severity = 'Low'
        
        # 10x historical average
        if cat in cat_stats.index and amount > 10 * cat_stats.loc[cat, 'mean']:
            explanations.append(f"Amount ${amount:,.2f} is >10× historical average ${cat_stats.loc[cat, 'mean']:,.2f} for {cat}")
            severity = 'High'
        
        # Larger than historical max
        elif cat in cat_stats.index and amount > cat_stats.loc[cat, 'max']:
            explanations.append(f"Amount ${amount:,.2f} exceeds historical max ${cat_stats.loc[cat, 'max']:,.2f} for {cat}")
            severity = 'Medium'
        
        # Overall z-score outlier
        if overall_std > 0:
            z_score = abs((amount - overall_mean) / overall_std)
            if z_score > 5:
                explanations.append(f"Amount is {z_score:.1f} standard deviations above overall historical mean")
                severity = 'High'
            elif z_score > 3:
                explanations.append(f"Amount is {z_score:.1f} standard deviations above overall historical mean")
                if severity != 'High':
                    severity = 'Medium'
        
        if explanations:
            anomalies.append({
                'row_index': int(idx),
                'data': row.to_dict(),
                'explanation': '; '.join(explanations),
                'severity': severity
            })
    
    return anomalies

if __name__ == '__main__':
    app.run(port=5000, debug=True)