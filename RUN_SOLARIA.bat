@echo off
echo Booting Solaria Ground Station Dashboard...
python -m pip install -q numpy pandas matplotlib scipy requests scikit-learn streamlit
python -m streamlit run 06_solaria_dashboard.py --theme.base="dark" --theme.backgroundColor="#090d16" --theme.secondaryBackgroundColor="#111827" --theme.primaryColor="#38bdf8" --theme.textColor="#f1f5f9"
pause