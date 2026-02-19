import streamlit as st
import pandas as pd

def main():
    st.set_page_config(page_title="AutoML Studio", layout="wide")
    st.title("🚀 AutoML Studio")
    st.write("Upload your data and start building models in one click.")
    
    uploaded_file = st.file_size_limit = 200 * 1024 * 1024 # 200MB
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write(df.head())

if __name__ == "__main__":
    main()
